#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "train.h"

volatile int train_stop_requested = 0;

static Matrix* rand_scaled(int rows, int cols, float std, float extra)
{
    Matrix* t = matrix_random(rows, cols, std);
    Matrix* r = matrix_scale(t, extra);
    matrix_free(t);
    return r;
}//给定标准差STD，再乘系数

//初始化模型参数
//随机化参数建议由AI给出（STD，RES）

void train_model_init(Model* m)
{
    const float STD = 0.02f;
    const float RES = 1.0f / sqrtf(2.0f * (float)N_LAYERS);

    m->wte = matrix_random(VOCAB_SIZE, D_MODEL, STD);
    m->wpe = matrix_random(SEQ_LEN, D_MODEL, STD);

    for (int l = 0; l < N_LAYERS; l++) {
        DecoderBlock* w = &m->blocks[l];

        w->L1_gamma = matrix_ones(1, D_MODEL);
        w->L1_beta  = matrix_zeros(1, D_MODEL);
        w->L2_gamma = matrix_ones(1, D_MODEL);
        w->L2_beta  = matrix_zeros(1, D_MODEL);

        for (int h = 0; h < N_HEADS; h++) {
            w->attn.heads[h].Wq = matrix_random(D_MODEL, D_HEAD, STD);
            w->attn.heads[h].Wk = matrix_random(D_MODEL, D_HEAD, STD);
            w->attn.heads[h].Wv = matrix_random(D_MODEL, D_HEAD, STD);
        }
        w->attn.Wo = rand_scaled(D_MODEL, D_MODEL, STD, RES);

        w->ffn.W1 = matrix_random(D_MODEL, D_FF, STD);
        w->ffn.b1 = matrix_zeros(1, D_FF);
        w->ffn.W2 = rand_scaled(D_FF, D_MODEL, STD, RES);
        w->ffn.b2 = matrix_zeros(1, D_MODEL);
    }

    m->l_f_gamma = matrix_ones(1, D_MODEL);
    m->l_f_beta  = matrix_zeros(1, D_MODEL);
    m->lm_head   = matrix_random(D_MODEL, VOCAB_SIZE, STD);
}

void train_model_free(Model* m)
{
    if (m == NULL) return;

    matrix_free(m->wte);
    matrix_free(m->wpe);

    for (int l = 0; l < N_LAYERS; l++) {
        DecoderBlock* w = &m->blocks[l];
        matrix_free(w->L1_gamma);
        matrix_free(w->L1_beta);
        for (int h = 0; h < N_HEADS; h++) {
            matrix_free(w->attn.heads[h].Wq);
            matrix_free(w->attn.heads[h].Wk);
            matrix_free(w->attn.heads[h].Wv);
        }
        matrix_free(w->attn.Wo);
        matrix_free(w->L2_gamma);
        matrix_free(w->L2_beta);
        matrix_free(w->ffn.W1);
        matrix_free(w->ffn.b1);
        matrix_free(w->ffn.W2);
        matrix_free(w->ffn.b2);
    }

    matrix_free(m->l_f_gamma);
    matrix_free(m->l_f_beta);
    matrix_free(m->lm_head);
    free(m);
}

//学习率调度（线性warm-up+余弦退火）

float train_lr(const TrainConfig* c, int step)
{
    if (step <= 0) return 0.0f;
    if (c->warmup_steps > 0 && step < c->warmup_steps)
        return c->lr_max * (float)step / (float)c->warmup_steps;//线性warmup

    if (c->total_steps <= c->warmup_steps) return c->lr_max;//防呆，总步数<=warmup步数时直接返回最大学习率
    if (step >= c->total_steps) return c->lr_min;

    float p = (float)(step - c->warmup_steps) /
              (float)(c->total_steps - c->warmup_steps);
    return c->lr_min + 0.5f * (c->lr_max - c->lr_min) * (1.0f + cosf(3.14159265358979f * p));//余弦退火
}

//全局梯度范数裁剪

float train_clip_norm(Model* m, Grads* g, float max_norm)
{
    ParamList L;
    params_build(m, g, &L);//按固定顺序拿到梯度矩阵

    double sum_sq = 0.0;
    for (int i = 0; i < L.n; i++) {
        int cnt = L.g[i]->rows * L.g[i]->cols;
        const float* gd = L.g[i]->data;
        for (int k = 0; k < cnt; k++) sum_sq += (double)gd[k] * (double)gd[k];
    }

    float norm = (float)sqrt(sum_sq);

    if (max_norm > 0.0f && norm > max_norm && norm > 0.0f) {
        float s = max_norm / norm;
        for (int i = 0; i < L.n; i++) {
            int cnt = L.g[i]->rows * L.g[i]->cols;
            float* gd = L.g[i]->data;
            for (int k = 0; k < cnt; k++) gd[k] *= s;
        }
    }
    return norm;
}

//单步训练

float train_step(Model* m, Grads* g, TrainState* ts,
                 const int* ids, int B, int T)
{
    grads_zero(g);                                        

    float loss = backward_batch(ids, B, T, m, g);         

    float gn = train_clip_norm(m, g, ts->cfg.clip_norm);  

    ts->step++;                                           
    float lr = train_lr(&ts->cfg, ts->step);

    adam_step(m, g, ts->adam, lr,
              ts->cfg.beta1, ts->cfg.beta2, ts->cfg.eps,
              ts->cfg.weight_decay);                      

    ts->last_lr = lr;
    ts->last_gn = gn;
    return loss;
}

//训练循环

float train_run(Model* m, Grads* g, TrainState* ts,
                const int* ids, int samples, int T, int epochs)
{
    if (samples <= 0 || T <= 0 || T > SEQ_LEN || epochs <= 0) {
        fprintf(stderr, "train_run: 参数不合法 (samples=%d, T=%d, epochs=%d)\n",
                samples, T, epochs);
        return 0.0f;
    }
    if (ts->adam == NULL) {
        fprintf(stderr, "train_run: ts->adam 为空，请先 adam_create()\n");
        return 0.0f;
    }

    const int B  = ts->cfg.batch_size > 0 ? ts->cfg.batch_size : 1;
    const int S  = T + 1;                      //每条样本的 token 数
    const int nbatch = (samples + B - 1) / B;  //每轮的批数

    //total_steps只影响学习率调度认为的总更新次数，没填就按实际次数计算
    if (ts->cfg.total_steps <= 0)
        ts->cfg.total_steps = epochs * nbatch;

    int*   order = (int*)malloc((size_t)samples * sizeof(int));
    int*   scratch = (int*)malloc((size_t)B * (size_t)S * sizeof(int));//用于拷贝打乱后的样本
    if (order == NULL || scratch == NULL) {
        free(order);
        free(scratch);
        fprintf(stderr, "train_run: 内存分配失败\n");
        return 0.0f;
    }

    float last_avg = 0.0f;

    for (int ep = 0; ep < epochs; ep++) {
        if (train_stop_requested) break;

        //随机样本顺序
        for (int i = 0; i < samples; i++) order[i] = i;
        if (ts->cfg.shuffle) {
            for (int i = samples - 1; i > 0; i--) {
                int j = rand() % (i + 1);
                int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }

        double epoch_sum = 0.0;//用于打表
        int    epoch_steps = 0;//用于打表

        for (int start = 0; start < samples; start += B) {//访问每个样本的起点
            if (train_stop_requested) break;
            int b = samples - start;
            if (b > B) b = B;

            const int* batch_ptr;
            if (!ts->cfg.shuffle) {
                //顺序访问，直接用原指针
                batch_ptr = ids + (size_t)start * S;
            } else {
                //将打乱后的样本拷进连续内存中
                for (int j = 0; j < b; j++)
                    memcpy(scratch + (size_t)j * S,
                           ids + (size_t)order[start + j] * S,
                           (size_t)S * sizeof(int));
                batch_ptr = scratch;
            }

            float loss = train_step(m, g, ts, batch_ptr, b, T);

            epoch_sum += loss;
            epoch_steps++;

            if (ts->cfg.log_every > 0 && ts->step % ts->cfg.log_every == 0) {
                train_log("step %6d  loss=%.4f  lr=%.2e  |g|=%.3f\n",
                          ts->step, loss, ts->last_lr, ts->last_gn);
            }
        }

        last_avg = (epoch_steps > 0) ? (float)(epoch_sum / epoch_steps) : 0.0f;
        train_log("epoch %d/%d  avg_loss=%.4f  step=%d  lr=%.2e\n",
                  ep + 1, epochs, last_avg, ts->step, ts->last_lr);
        if (train_stop_requested) break;
    }

    free(order);
    free(scratch);
    return last_avg;
}