#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "optimizer.h"

//构建参数表，使得可以按固定顺序遍历所有参数和梯度，指针数组params直接指向对应的参数地址

void COPY(Matrix* P, Matrix* G, ParamList* PARAMS, int* N) {//拷贝单个参数
    PARAMS->p[*N] = P;
    PARAMS->g[*N] = G;
    (*N)++;
}

void params_build(Model* m, Grads* gr, ParamList* params) {
    int* n = &(params->n);
    *n = 0;

    #define copy(P, G) COPY(P, G, params, n)

    copy(m->wte, gr->wte);
    copy(m->wpe, gr->wpe);

    for(int l = 0; l < N_LAYERS; l++) {
        DecoderBlock* w = &m->blocks[l];
        BlockGrad* gb = &gr->blocks[l];

        copy(w->L1_gamma, gb->L1_gamma);
        copy(w->L1_beta, gb->L1_beta);

        for(int h = 0; h < N_HEADS; h++) {
            copy(w->attn.heads[h].Wq, gb->Wq[h]);
            copy(w->attn.heads[h].Wk, gb->Wk[h]);
            copy(w->attn.heads[h].Wv, gb->Wv[h]);
        }

        copy(w->attn.Wo, gb->Wo);
        copy(w->L2_gamma, gb->L2_gamma);
        copy(w->L2_beta, gb->L2_beta);
        copy(w->ffn.W1, gb->W1);
        copy(w->ffn.b1, gb->b1);
        copy(w->ffn.W2, gb->W2);
        copy(w->ffn.b2, gb->b2);
    }

    copy(m->l_f_gamma, gr->l_f_gamma);
    copy(m->l_f_beta, gr->l_f_beta);
    copy(m->lm_head, gr->lm_head);

    #undef copy
}

//构建Adam参数表

void ADAM_ZEROS(int R, int C, AdamState* ST, int* N) {
    ST->m[*N] = matrix_zeros(R, C);
    ST->v[*N] = matrix_zeros(R, C);
    (*N)++;
}

AdamState* adam_create(void) {
    AdamState* st = (AdamState*)malloc(sizeof(AdamState));
    if (st == NULL) {
        printf("adam_create: 结构体内存分配失败\n");
        free(st);
        return NULL;
    }
    st->t = 0;

    int* n = (int*)malloc(sizeof(int));
    if (n == NULL) {
        printf("adam_create: 计数器内存分配失败\n");
        free(n);
        return NULL;
    }
    *n = 0;

    #define adam_zeros(R, C) ADAM_ZEROS(R, C, st, n)

    adam_zeros(VOCAB_SIZE, D_MODEL);                //wte
    adam_zeros(SEQ_LEN, D_MODEL);                   //wpe

    for(int l = 0; l < N_LAYERS; l++) {
        adam_zeros(1, D_MODEL);                     //L1_gamma
        adam_zeros(1, D_MODEL);                     //L1_beta
        for(int h = 0; h < N_HEADS; h++) {
            adam_zeros(D_MODEL, D_HEAD);            //Wq
            adam_zeros(D_MODEL, D_HEAD);            //Wk
            adam_zeros(D_MODEL, D_HEAD);            //Wv
        }
        adam_zeros(D_MODEL, D_MODEL);               //Wo
        adam_zeros(1, D_MODEL);                     //L2_gamma
        adam_zeros(1, D_MODEL);                     //L2_beta
        adam_zeros(D_MODEL, D_FF);                  //W1
        adam_zeros(1, D_FF);                        //b1
        adam_zeros(D_FF, D_MODEL);                  //W2
        adam_zeros(1, D_MODEL);                     //b2
    }

    adam_zeros(1, D_MODEL);                         //l_f_gamma
    adam_zeros(1, D_MODEL);                         //l_f_beta
    adam_zeros(D_MODEL, VOCAB_SIZE);                //lm_head

    free(n);    
    #undef adam_zeros

    return st;
}

void adam_free(AdamState* st) {
    for(int i = 0; i < PARAM_COUNT; i++){
        matrix_free(st->m[i]);
        matrix_free(st->v[i]);
    }
    free(st);
    return;
}

void adam_step(Model* m, Grads* g, AdamState* st, float lr, float beta1, float beta2, float eps, float lamda) {
    ParamList L;
    params_build(m, g, &L);
    
    st->t++;
    for(int i = 0; i < PARAM_COUNT; i++) {
        
        int cnt = (L.p[i]-> rows) * (L.p[i]-> cols);//待更新参数矩阵元素个数
        float bc1 = (1 - powf(beta1, st->t));
        float bc2 = (1 - powf(beta2, st->t));

        //定义中间变量指针减少寻址次数
        float* p = L.p[i]->data;
        const float* gd = L.g[i]->data;
        float* m_tm1 = st->m[i]->data;
        float* v_tm1 = st->v[i]->data;
        
        for(int j = 0; j < cnt; j++) {//参数更新
            float gj = gd[j];
            float mt = beta1 * m_tm1[j] + (1 - beta1) * gj;
            float vt = beta2 * v_tm1[j] + (1 - beta2) * gj * gj;
            float mthat = mt / bc1;
            float vthat = vt / bc2;
            
            p[j] = L.p[i]-> data[j] - lr * (mthat / (sqrtf(vthat) + eps) + lamda * (p[j]));
            m_tm1[j] = mt;
            v_tm1[j] = vt;
        }
    }
}