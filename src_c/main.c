#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "model.h"
#include "loader.h"
#include "kvcache.h"
#include "vocab_dict.h"

#define REP_PENALTY 1.15f
#define REP_WINDOW  48

static int char_to_id(const char* ch) {
    for (int i = 4; i < VOCAB_SIZE; i++)
        if (strcmp(vocab_dict[i], ch) == 0) return i;
    return 3;
}

/*重复惩罚，针对最近token*/
static void penalty(float* logits, const int* hist, int n) {
    for (int i = 0; i < n; i++) {
        int t = hist[i];
        if (t < 4 || t >= VOCAB_SIZE) continue;
        if (logits[t] > 0) logits[t] /= REP_PENALTY;
        else logits[t] *= REP_PENALTY;
    }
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

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    srand((unsigned int)time(NULL));

    char wpath[512];
    if (argc > 1) {
        snprintf(wpath, sizeof wpath, "%s", argv[1]);
    } else {
        char names[32][128];
        int nw = list_weights(names, 32);
        printf("可用权重文件（../checkpoints）:\n");
        for (int i = 0; i < nw; i++) printf("  [%d] %s\n", i + 1, names[i]);
        printf("选择权重文件编号（回车=1，也可直接输入路径）: ");
        fflush(stdout);
        char buf[512];
        if (fgets(buf, sizeof buf, stdin) == NULL) buf[0] = '\0';
        buf[strcspn(buf, "\r\n")] = '\0';
        int idx = atoi(buf);
        if (buf[0] == '\0') {
            if (nw > 0) snprintf(wpath, sizeof wpath, "../checkpoints/%s", names[0]);
            else snprintf(wpath, sizeof wpath, "../checkpoints/weights.bin");
        } else if (idx >= 1 && idx <= nw && buf[0] >= '0' && buf[0] <= '9') {
            snprintf(wpath, sizeof wpath, "../checkpoints/%s", names[idx - 1]);
        } else {
            snprintf(wpath, sizeof wpath, "%s", buf);
        }
    }
    printf("权重文件: %s\n", wpath);

    Model m;
    load_weights(&m, wpath);

    char* prompt = (char*)malloc(100000);
    int* all_ids = (int*)malloc(100000 * sizeof(int));
    if (!prompt || !all_ids) return 1;

    printf("请输入开头(按回车确认): ");
    fflush(stdout);
    if (!fgets(prompt, 100000, stdin)) prompt[0] = '\0';
    prompt[strcspn(prompt, "\r\n")] = '\0';

    int plen = 0;
    char ch[8];
    for (char* p = prompt; *p && plen < 100000; ) {
        int len = 1;
        unsigned char c = (unsigned char)*p;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        memcpy(ch, p, len); ch[len] = '\0';
        all_ids[plen] = char_to_id(ch);
        plen++ ;
        p += len;
    }
    if (plen == 0) { printf("未解析到字符\n"); fflush(stdout); system("pause"); return 0; }

    KVCache cache;
    kv_init(&cache);
    Matrix* logits = model_prefill(all_ids, plen, &m, &cache);
    printf("%s", prompt);
    fflush(stdout);

    
    int max_new = 300;


    for (int step = 0; step < max_new && logits; step++) {
        float* row = logits->data;
        int win = cache.len < REP_WINDOW ? cache.len : REP_WINDOW;
        penalty(row, all_ids + cache.len - win, win);
        for (int i = 0; i < 4; i++) row[i] = -1e9f;

        int next = sample_token(row, VOCAB_SIZE, TEMPERATURE);
        if (strcmp(vocab_dict[next], "\n") != 0) printf("%s", vocab_dict[next]);
        fflush(stdout);

        if (cache.len >= SEQ_LEN) { matrix_free(logits); logits = NULL; break; }
        all_ids[cache.len] = next;
        matrix_free(logits);
        logits = model_step(next, &m, &cache);
    }

    printf("\n");
    matrix_free(logits);
    kv_free(&cache);
    free_model(&m);
    free(prompt);
    free(all_ids);
    fflush(stdout);
    system("pause");
    return 0;
}
