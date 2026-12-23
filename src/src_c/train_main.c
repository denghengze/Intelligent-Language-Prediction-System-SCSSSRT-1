/* ============================================================================
 *  train_main.c —— 训练入口（本文件由 AI 编写）
 *
 *  编译（在 src_c 目录下，不能把 main.c / tokenizer.c 一起编，它们各有 main）：
 *      gcc -O2 -o train.exe train_main.c train.c backward.c optimizer.c ^
 *          sample.c matrix.c model.c loader.c -lm
 *
 *  直接运行 train.exe，按提示输入即可：
 *      · 从头训练（随机初始化）或加载已有权重继续训练
 *      · 超参数直接回车用默认值（默认值可用 -D 宏覆盖，如 -DTRAIN_DEF_T=64）
 *      · 训练结束把权重写回文件，格式与 loader.c 完全一致，推理端可直接读取
 * ==========================================================================*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <stdarg.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include "train.h"
#include "sample.h"
#include "loader.h"

static FILE* g_log = NULL;

void train_log(const char* fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    fflush(stdout);

    if (g_log != NULL) {
        va_start(ap, fmt);
        vfprintf(g_log, fmt, ap);
        va_end(ap);
        fflush(g_log);
    }
}

static void on_sigint(int sig)
{
    (void)sig;
    train_stop_requested = 1;
}

#ifdef _WIN32
static BOOL WINAPI on_ctrl(DWORD type)
{
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
        train_stop_requested = 1;
        return TRUE;
    }
    return FALSE;
}
#endif

/* ------------------------- 默认超参数（可用 -D 覆盖） ------------------------- */
#ifndef TRAIN_DEF_T
#define TRAIN_DEF_T   SEQ_LEN          /* 输入长度 T，1..SEQ_LEN */
#endif
#ifndef TRAIN_DEF_B
#define TRAIN_DEF_B   4                /* batch_size */
#endif
#ifndef TRAIN_DEF_EPOCHS
#define TRAIN_DEF_EPOCHS 1             /* 训练轮数 */
#endif
#ifndef TRAIN_DEF_LR_MAX
#define TRAIN_DEF_LR_MAX 1e-3f
#endif
#ifndef TRAIN_DEF_LR_MIN
#define TRAIN_DEF_LR_MIN 1e-4f
#endif
#ifndef TRAIN_DEF_WARMUP
#define TRAIN_DEF_WARMUP 500
#endif
#ifndef TRAIN_DEF_WD
#define TRAIN_DEF_WD  0.1f             /* AdamW 权重衰减 */
#endif
#ifndef TRAIN_DEF_CLIP
#define TRAIN_DEF_CLIP 1.0f            /* 全局梯度范数裁剪，<=0 不裁 */
#endif
#ifndef TRAIN_DEF_LOG
#define TRAIN_DEF_LOG 1                /* 每多少步打印一行 */
#endif
#ifndef TRAIN_DEF_SHUFFLE
#define TRAIN_DEF_SHUFFLE 1            /* 每轮是否打乱 */
#endif

#define TRAIN_DEF_WEIGHTS "../checkpoints/weights.bin"
#define TRAIN_DEF_LOGFILE "../src_c/logs/train_log.txt"

/* ------------------------------- 输入辅助 ------------------------------- */

static void trim_newline(char* s)
{
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
}

static int ask_int(const char* name, int def)
{
    char buf[128];
    printf("%-16s[%d]: ", name, def);
    fflush(stdout);
    if (fgets(buf, sizeof buf, stdin) == NULL) return def;
    trim_newline(buf);
    if (buf[0] == '\0') return def;
    return atoi(buf);
}

static float ask_float(const char* name, float def)
{
    char buf[128];
    printf("%-16s[%g]: ", name, def);
    fflush(stdout);
    if (fgets(buf, sizeof buf, stdin) == NULL) return def;
    trim_newline(buf);
    if (buf[0] == '\0') return def;
    return (float)atof(buf);
}

static void ask_str(const char* name, const char* def, char* out, size_t n)
{
    char buf[512];
    printf("%-16s[%s]: ", name, def);
    fflush(stdout);
    if (fgets(buf, sizeof buf, stdin) == NULL) { snprintf(out, n, "%s", def); return; }
    trim_newline(buf);
    snprintf(out, n, "%s", buf[0] ? buf : def);
}

static int cmp_name(const void* a, const void* b)
{
    return strcmp((const char*)a, (const char*)b);
}

static int list_weights(char names[][128], int maxn)
{
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA("../checkpoints/*.bin*", &fd);
    int n = 0;
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        if (n < maxn) {
            snprintf(names[n], 128, "%.127s", fd.cFileName);
            n++;
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    qsort(names, n, 128, cmp_name);
    return n;
#else
    (void)names;
    (void)maxn;
    return 0;
#endif
}

static int next_weights_c(char* out, size_t n)
{
    int next = 1;
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA("../checkpoints/weights_c_*.bin", &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            int k = 0;
            if (sscanf(fd.cFileName, "weights_c_%d.bin", &k) == 1 && k >= next) next = k + 1;
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#endif
    snprintf(out, n, "../checkpoints/weights_c_%d.bin", next);
    return next;
}

/* ------------------------------- 权重保存 -------------------------------
 * 顺序与 loader.c 的 load_weights 逐项对应：
 *   header: VOCAB_SIZE, D_MODEL, N_LAYERS, D_FF （4 个 int）
 *   wte, wpe
 *   每层: L1_gamma, L1_beta, 每头 Wq/Wk/Wv, Wo, L2_gamma, L2_beta,
 *         W1, b1, W2, b2
 *   l_f_gamma, l_f_beta, lm_head
 * ------------------------------------------------------------------------ */

static int save_weights(const Model* m, const char* filename)
{
    FILE* f = fopen(filename, "wb");
    if (f == NULL) { perror("保存权重失败"); return 0; }

    int hdr[4];
    hdr[0] = VOCAB_SIZE;
    hdr[1] = D_MODEL;
    hdr[2] = N_LAYERS;
    hdr[3] = D_FF;
    fwrite(hdr, sizeof(int), 4, f);

    fwrite(m->wte->data, sizeof(float), (size_t)VOCAB_SIZE * D_MODEL, f);
    fwrite(m->wpe->data, sizeof(float), (size_t)SEQ_LEN * D_MODEL, f);

    for (int l = 0; l < N_LAYERS; l++) {
        const DecoderBlock* w = &m->blocks[l];

        fwrite(w->L1_gamma->data, sizeof(float), D_MODEL, f);
        fwrite(w->L1_beta->data, sizeof(float), D_MODEL, f);

        for (int h = 0; h < N_HEADS; h++) {
            fwrite(w->attn.heads[h].Wq->data, sizeof(float), (size_t)D_MODEL * D_HEAD, f);
            fwrite(w->attn.heads[h].Wk->data, sizeof(float), (size_t)D_MODEL * D_HEAD, f);
            fwrite(w->attn.heads[h].Wv->data, sizeof(float), (size_t)D_MODEL * D_HEAD, f);
        }

        fwrite(w->attn.Wo->data, sizeof(float), (size_t)D_MODEL * D_MODEL, f);
        fwrite(w->L2_gamma->data, sizeof(float), D_MODEL, f);
        fwrite(w->L2_beta->data, sizeof(float), D_MODEL, f);

        fwrite(w->ffn.W1->data, sizeof(float), (size_t)D_MODEL * D_FF, f);
        fwrite(w->ffn.b1->data, sizeof(float), D_FF, f);
        fwrite(w->ffn.W2->data, sizeof(float), (size_t)D_FF * D_MODEL, f);
        fwrite(w->ffn.b2->data, sizeof(float), D_MODEL, f);
    }

    fwrite(m->l_f_gamma->data, sizeof(float), D_MODEL, f);
    fwrite(m->l_f_beta->data, sizeof(float), D_MODEL, f);
    fwrite(m->lm_head->data, sizeof(float), (size_t)D_MODEL * VOCAB_SIZE, f);

    fclose(f);
    return 1;
}

/* --------------------------------- main --------------------------------- */

int main(void)
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCtrlHandler(NULL, FALSE);
    SetConsoleCtrlHandler(on_ctrl, TRUE);
#endif
    srand((unsigned)time(NULL));
    signal(SIGINT, on_sigint);

    printf("项目设计：邓恒泽 261880053 吕钱成 261880058\n\n");
    printf("==================== 语言模型训练 ====================\n");
    printf("模型: D_MODEL=%d N_LAYERS=%d N_HEADS=%d D_HEAD=%d D_FF=%d VOCAB_SIZE=%d SEQ_LEN=%d\n",
           D_MODEL, N_LAYERS, N_HEADS, D_HEAD, D_FF, VOCAB_SIZE, SEQ_LEN);
    printf("数据: ./finetune_data/clean/ids.txt\n");
    printf("提示: 每项直接回车使用方括号里的默认值；训练中按 Ctrl+C 可中止并保存，日志写入日志文件\n\n");

    char loadpath[512] = "";
    int resume = 0;

    {
        char names[32][128];
        int nw = list_weights(names, 32);
        printf("选择要训练的权重文件（../checkpoints）:\n  [0] 从头开始（随机初始化）\n");
        for (int i = 0; i < nw; i++) printf("  [%d] %s\n", i + 1, names[i]);
        printf("输入编号或路径 [0]: ");
        fflush(stdout);
        char buf[512];
        if (fgets(buf, sizeof buf, stdin) == NULL) buf[0] = '\0';
        trim_newline(buf);
        int idx = atoi(buf);
        if (buf[0] == '\0' || strcmp(buf, "0") == 0) {
            resume = 0;
        } else if (buf[0] >= '0' && buf[0] <= '9') {
            if (idx >= 1 && idx <= nw) {
                snprintf(loadpath, sizeof loadpath, "../checkpoints/%s", names[idx - 1]);
                resume = 1;
            } else {
                printf("没有编号 %s 的权重文件\n", buf);
                return 1;
            }
        } else {
            snprintf(loadpath, sizeof loadpath, "%s", buf);
            resume = 1;
        }
    }

    char wpath[512];
    char defsave[512];
    if (resume) snprintf(defsave, sizeof defsave, "%s", loadpath);
    else next_weights_c(defsave, sizeof defsave);
    ask_str("保存权重文件", defsave, wpath, sizeof wpath);

    int T = ask_int("T (1..SEQ_LEN)", TRAIN_DEF_T);
    if (T < 1 || T > SEQ_LEN) {
        printf("T 必须在 1..%d 之间\n", SEQ_LEN);
        return 1;
    }

    int B       = ask_int("batch_size", TRAIN_DEF_B);
    int epochs  = ask_int("epochs", TRAIN_DEF_EPOCHS);
    float lr_max = ask_float("lr_max", resume ? 1e-4f : TRAIN_DEF_LR_MAX);
    float lr_min = ask_float("lr_min", resume ? 1e-5f : TRAIN_DEF_LR_MIN);
    int warmup   = ask_int("warmup_steps", resume ? 50 : TRAIN_DEF_WARMUP);
    float wd     = ask_float("weight_decay", TRAIN_DEF_WD);
    float clip   = ask_float("clip_norm", TRAIN_DEF_CLIP);
    int log_every = ask_int("log_every", TRAIN_DEF_LOG);
    int shuffle  = ask_int("shuffle (1/0)", TRAIN_DEF_SHUFFLE);

    char logpath[512];
    ask_str("日志文件", TRAIN_DEF_LOGFILE, logpath, sizeof logpath);

    if (B <= 0 || epochs <= 0) {
        printf("batch_size / epochs 必须大于 0\n");
        return 1;
    }

    g_log = fopen(logpath, "a");
    if (g_log != NULL) {
        time_t now = time(NULL);
        struct tm* lt = localtime(&now);
        fprintf(g_log, "\n========== 语言模型训练日志  %04d-%02d-%02d %02d:%02d:%02d ==========\n",
                lt->tm_year + 1900, lt->tm_mon + 1, lt->tm_mday,
                lt->tm_hour, lt->tm_min, lt->tm_sec);
        fprintf(g_log, "模型: D_MODEL=%d N_LAYERS=%d N_HEADS=%d D_HEAD=%d D_FF=%d VOCAB_SIZE=%d SEQ_LEN=%d\n",
                D_MODEL, N_LAYERS, N_HEADS, D_HEAD, D_FF, VOCAB_SIZE, SEQ_LEN);
        fprintf(g_log, "T=%d  batch_size=%d  epochs=%d  log_every=%d  shuffle=%d\n",
                T, B, epochs, log_every, shuffle);
        fprintf(g_log, "lr_max=%g  lr_min=%g  warmup_steps=%d  weight_decay=%g  clip_norm=%g\n",
                lr_max, lr_min, warmup, wd, clip);
        if (resume) fprintf(g_log, "加载权重: %s\n", loadpath);
        fprintf(g_log, "保存权重: %s\n", wpath);
        fflush(g_log);
    } else {
        printf("打不开日志文件 %s，只输出到屏幕\n", logpath);
    }

    int samples = 0;
    int* ids = load_ids(T, &samples);
    if (ids == NULL) {
        printf("加载训练数据失败\n");
        return 1;
    }
    train_log("训练样本: %d 条（每条 %d 个 token）\n", samples, T + 1);

    Model* m = (Model*)malloc(sizeof(Model));
    if (m == NULL) { free_load_ids(ids); return 1; }
    memset(m, 0, sizeof(Model));

    if (resume) {
        FILE* tf = fopen(loadpath, "rb");
        if (tf == NULL) {
            train_log("打不开 %s，改为从头训练\n", loadpath);
            resume = 0;
        } else {
            fclose(tf);
        }
    }

    if (resume) {
        char path[512];
        snprintf(path, sizeof path, "%s", loadpath);
        load_weights(m, path);
        train_log("已从 %s 加载权重\n", loadpath);
    } else {
        train_model_init(m);
        train_log("已随机初始化模型\n");
    }

    Grads* g = grads_create();
    if (g == NULL) { train_model_free(m); free_load_ids(ids); return 1; }

    TrainState ts;
    memset(&ts, 0, sizeof ts);
    ts.adam = adam_create();
    if (ts.adam == NULL) { grads_free(g); train_model_free(m); free_load_ids(ids); return 1; }

    ts.cfg.lr_max = lr_max;
    ts.cfg.lr_min = lr_min;
    ts.cfg.weight_decay = wd;
    ts.cfg.clip_norm = clip;
    ts.cfg.beta1 = 0.9f;
    ts.cfg.beta2 = 0.999f;
    ts.cfg.eps = 1e-8f;
    ts.cfg.warmup_steps = warmup;
    ts.cfg.total_steps = 0;
    ts.cfg.batch_size = B;
    ts.cfg.log_every = log_every;
    ts.cfg.shuffle = shuffle;
    ts.step = 0;

    float loss0 = get_loss(ids, T, m);
    train_log("训练前 loss = %.4f（随机初始化时预期约 ln(%d)=%.4f）\n",
              loss0, VOCAB_SIZE, logf((float)VOCAB_SIZE));

    clock_t t0 = clock();
    float avg = train_run(m, g, &ts, ids, samples, T, epochs);
    double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;

    train_log("\n训练结束: 平均 loss=%.4f  步数=%d  用时=%.1f s\n", avg, ts.step, sec);

    if (save_weights(m, wpath)) train_log("权重已保存到 %s\n", wpath);

    if (train_stop_requested)
        train_log("（已按 Ctrl+C 提前停止，保存的是当前 step=%d 的权重；下次用 resume 继续训练）\n",
                  ts.step);

    adam_free(ts.adam);
    grads_free(g);
    train_model_free(m);
    free_load_ids(ids);

    if (g_log != NULL) { fclose(g_log); g_log = NULL; }
    system("pause");
    return 0;
}

/* ============================================================================
 *  （以上 train_main.c 由 AI 编写）
 * ==========================================================================*/
