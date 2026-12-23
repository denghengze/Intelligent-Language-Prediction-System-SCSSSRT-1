#include <stdio.h>
#include <stdlib.h>
#include "loader.h"

void load_weights(Model* m, char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("无法打开weights文件\n");
        exit(1);
    }

    int vocab_size, d_model, n_layers, d_ff;

    fread(&vocab_size, sizeof(int), 1, f);
    fread(&d_model, sizeof(int), 1, f);
    fread(&n_layers, sizeof(int), 1, f);
    fread(&d_ff, sizeof(int), 1, f);

    if(vocab_size != VOCAB_SIZE || d_model != D_MODEL || n_layers != N_LAYERS){
        printf("权重文件数据与 C 代码定义不一致\n");
        printf("权重文件: VOCAB_SIZE=%d, D_MODEL=%d, N_LAYERS=%d, D_FF=%d\n", vocab_size, d_model, n_layers, d_ff);
        printf("代码定义: VOCAB_SIZE=%d, D_MODEL=%d, N_LAYERS=%d, D_FF=%d\n", VOCAB_SIZE, D_MODEL, N_LAYERS, D_FF);
        exit(1);
    }


    m->wte = matrix_create(VOCAB_SIZE,D_MODEL);
    fread(m->wte->data, sizeof(float), VOCAB_SIZE*D_MODEL, f);

    m->wpe = matrix_create(SEQ_LEN, D_MODEL);
    fread(m->wpe->data, sizeof(float), SEQ_LEN*D_MODEL, f);

    for (int l = 0; l < N_LAYERS; l++) {
        m->blocks[l].L1_gamma = matrix_create(1, D_MODEL);
        fread(m->blocks[l].L1_gamma->data, sizeof(float), D_MODEL, f);
        m->blocks[l].L1_beta = matrix_create(1, D_MODEL);
        fread(m->blocks[l].L1_beta->data, sizeof(float), D_MODEL, f);

        for (int h = 0; h < N_HEADS; h++) {
            m->blocks[l].attn.heads[h].Wq = matrix_create(D_MODEL, D_HEAD);
            fread(m->blocks[l].attn.heads[h].Wq->data, sizeof(float), D_MODEL * D_HEAD, f);
            
            m->blocks[l].attn.heads[h].Wk = matrix_create(D_MODEL, D_HEAD);
            fread(m->blocks[l].attn.heads[h].Wk->data, sizeof(float), D_MODEL * D_HEAD, f);
            
            m->blocks[l].attn.heads[h].Wv = matrix_create(D_MODEL, D_HEAD);
            fread(m->blocks[l].attn.heads[h].Wv->data, sizeof(float), D_MODEL * D_HEAD, f);
        }

        m->blocks[l].attn.Wo = matrix_create(D_MODEL, D_MODEL);
        fread(m->blocks[l].attn.Wo->data, sizeof(float), D_MODEL * D_MODEL, f);

        m->blocks[l].L2_gamma = matrix_create(1, D_MODEL);
        fread(m->blocks[l].L2_gamma->data, sizeof(float), D_MODEL, f);
        m->blocks[l].L2_beta = matrix_create(1, D_MODEL);
        fread(m->blocks[l].L2_beta->data, sizeof(float), D_MODEL, f);

        m->blocks[l].ffn.W1 = matrix_create(D_MODEL, D_FF);
        fread(m->blocks[l].ffn.W1->data, sizeof(float), D_MODEL * D_FF, f);
        
        m->blocks[l].ffn.b1 = matrix_create(1, D_FF);
        fread(m->blocks[l].ffn.b1->data, sizeof(float), D_FF, f);
        
        m->blocks[l].ffn.W2 = matrix_create(D_FF, D_MODEL);
        fread(m->blocks[l].ffn.W2->data, sizeof(float), D_FF * D_MODEL, f);
        
        m->blocks[l].ffn.b2 = matrix_create(1, D_MODEL);
        fread(m->blocks[l].ffn.b2->data, sizeof(float), D_MODEL, f);
    }

    m->l_f_gamma = matrix_create(1, D_MODEL);
    fread(m->l_f_gamma->data, sizeof(float), D_MODEL, f);
    m->l_f_beta = matrix_create(1, D_MODEL);
    fread(m->l_f_beta->data, sizeof(float), D_MODEL, f);

    m->lm_head = matrix_create(D_MODEL, VOCAB_SIZE);
    fread(m->lm_head->data, sizeof(float), D_MODEL * VOCAB_SIZE, f);

    fclose(f);
    printf("权重成功加载\n");
}

void free_model(Model* m) {
    if (!m) return;

    if (m->wte) matrix_free(m->wte);
    if (m->wpe) matrix_free(m->wpe);

    for (int l = 0; l < N_LAYERS; l++) {
        if (m->blocks[l].L1_gamma) matrix_free(m->blocks[l].L1_gamma);
        if (m->blocks[l].L1_beta) matrix_free(m->blocks[l].L1_beta);
        for (int h = 0; h < N_HEADS; h++) {
            if (m->blocks[l].attn.heads[h].Wq) matrix_free(m->blocks[l].attn.heads[h].Wq);
            if (m->blocks[l].attn.heads[h].Wk) matrix_free(m->blocks[l].attn.heads[h].Wk);
            if (m->blocks[l].attn.heads[h].Wv) matrix_free(m->blocks[l].attn.heads[h].Wv);
        }
        if (m->blocks[l].attn.Wo) matrix_free(m->blocks[l].attn.Wo);
        if (m->blocks[l].L2_gamma) matrix_free(m->blocks[l].L2_gamma);
        if (m->blocks[l].L2_beta) matrix_free(m->blocks[l].L2_beta);
        if (m->blocks[l].ffn.W1) matrix_free(m->blocks[l].ffn.W1);
        if (m->blocks[l].ffn.b1) matrix_free(m->blocks[l].ffn.b1);
        if (m->blocks[l].ffn.W2) matrix_free(m->blocks[l].ffn.W2);
        if (m->blocks[l].ffn.b2) matrix_free(m->blocks[l].ffn.b2);
    }
    if (m->l_f_gamma) matrix_free(m->l_f_gamma);
    if (m->l_f_beta) matrix_free(m->l_f_beta);
    if (m->lm_head) matrix_free(m->lm_head);
}