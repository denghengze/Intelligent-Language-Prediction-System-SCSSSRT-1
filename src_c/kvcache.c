#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "kvcache.h"

static void add_bias_row(Matrix* m, Matrix* b) {
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            m->data[i * m->cols + j] += b->data[j];
}

static void store_kv(Matrix* dst, int row, Matrix* src) {
    memcpy(dst->data + row * D_HEAD, src->data, D_HEAD * sizeof(float));
}

static Matrix* prefill_block(Matrix* x, DecoderBlock* b, int l, KVCache* c) {
    int len = x->rows;
    Matrix* base = matrix_clone(x);
    matrix_layernorm(x, b->L1_gamma, b->L1_beta, 1e-5f);

    Matrix* concat = matrix_zeros(len, D_MODEL);
    for (int h = 0; h < N_HEADS; h++) {
        Matrix* q = matrix_mul(x, b->attn.heads[h].Wq);
        Matrix* k = matrix_mul(x, b->attn.heads[h].Wk);
        Matrix* v = matrix_mul(x, b->attn.heads[h].Wv);

        for (int i = 0; i < len; i++) {
            memcpy(c->K[l][h]->data + i * D_HEAD, k->data + i * D_HEAD, D_HEAD * sizeof(float));
            memcpy(c->V[l][h]->data + i * D_HEAD, v->data + i * D_HEAD, D_HEAD * sizeof(float));
        }

        Matrix* kt = matrix_transpose(k);
        Matrix* s = matrix_mul(q, kt);
        for (int i = 0; i < len; i++)
            for (int j = 0; j < len; j++)
                s->data[i * len + j] *= 1.0f / sqrtf((float)D_HEAD);
        for (int i = 0; i < len; i++)
            for (int j = i + 1; j < len; j++)
                s->data[i * len + j] = -1e9f;
        matrix_softmax(s);
        Matrix* o = matrix_mul(s, v);

        for (int i = 0; i < len; i++)
            for (int j = 0; j < D_HEAD; j++)
                concat->data[i * D_MODEL + h * D_HEAD + j] =
                    o->data[i * D_HEAD + j];

        matrix_free(q); matrix_free(k); matrix_free(v);
        matrix_free(kt); matrix_free(s); matrix_free(o);
    }

    Matrix* proj = matrix_mul(concat, b->attn.Wo);
    matrix_add_inplace(base, proj);
    matrix_free(proj); matrix_free(concat);

    Matrix* out = matrix_clone(base);
    matrix_layernorm(base, b->L2_gamma, b->L2_beta, 1e-5f);
    Matrix* f = ffn_forward(base, &b->ffn);
    matrix_add_inplace(out, f);
    matrix_free(f); matrix_free(base);
    return out;
}

static Matrix* step_block(Matrix* x, DecoderBlock* b, int l, KVCache* c) {
    int pos = c->len;
    Matrix* base = matrix_clone(x);
    matrix_layernorm(x, b->L1_gamma, b->L1_beta, 1e-5f);

    Matrix* concat = matrix_zeros(1, D_MODEL);
    for (int h = 0; h < N_HEADS; h++) {
        Matrix* q = matrix_mul(x, b->attn.heads[h].Wq);
        Matrix* k = matrix_mul(x, b->attn.heads[h].Wk);
        Matrix* v = matrix_mul(x, b->attn.heads[h].Wv);
        store_kv(c->K[l][h], pos, k);
        store_kv(c->V[l][h], pos, v);

        float score[SEQ_LEN];
        float mx = -1e30f;
        for (int j = 0; j <= pos; j++) {
            float dot = 0.0f;
            const float* kj = c->K[l][h]->data + j * D_HEAD;
            for (int t = 0; t < D_HEAD; t++) dot += q->data[t] * kj[t];
            dot *= 1.0f / sqrtf((float)D_HEAD);
            score[j] = dot;
            if (dot > mx) mx = dot;
        }
        float sum = 0.0f;
        for (int j = 0; j <= pos; j++) {
            score[j] = expf(score[j] - mx);
            sum += score[j];
        }
        for (int j = 0; j <= pos; j++) score[j] /= sum;

        float* out = concat->data + h * D_HEAD;
        for (int t = 0; t < D_HEAD; t++) out[t] = 0.0f;
        for (int j = 0; j <= pos; j++) {
            const float* vj = c->V[l][h]->data + j * D_HEAD;
            for (int t = 0; t < D_HEAD; t++) out[t] += score[j] * vj[t];
        }
        matrix_free(q); matrix_free(k); matrix_free(v);
    }

    Matrix* proj = matrix_mul(concat, b->attn.Wo);
    matrix_add_inplace(base, proj);
    matrix_free(proj); matrix_free(concat);

    Matrix* out = matrix_clone(base);
    matrix_layernorm(base, b->L2_gamma, b->L2_beta, 1e-5f);
    Matrix* f = ffn_forward(base, &b->ffn);
    matrix_add_inplace(out, f);
    matrix_free(f); matrix_free(base);
    return out;
}

void kv_init(KVCache* c) {
    for (int l = 0; l < N_LAYERS; l++)
        for (int h = 0; h < N_HEADS; h++) {
            c->K[l][h] = matrix_zeros(SEQ_LEN, D_HEAD);
            c->V[l][h] = matrix_zeros(SEQ_LEN, D_HEAD);
        }
    c->len = 0;
}

void kv_free(KVCache* c) {
    for (int l = 0; l < N_LAYERS; l++)
        for (int h = 0; h < N_HEADS; h++) {
            matrix_free(c->K[l][h]);
            matrix_free(c->V[l][h]);
        }
    c->len = 0;
}

Matrix* model_prefill(const int* ids, int len, Model* m, KVCache* c) {
    if (len <= 0 || len > SEQ_LEN) return NULL;
    Matrix* x = matrix_zeros(len, D_MODEL);
    for (int i = 0; i < len; i++)
        for (int j = 0; j < D_MODEL; j++)
            x->data[i * D_MODEL + j] =
                m->wte->data[ids[i] * D_MODEL + j] + m->wpe->data[i * D_MODEL + j];

    for (int l = 0; l < N_LAYERS; l++) {
        Matrix* next = prefill_block(x, &m->blocks[l], l, c);
        matrix_free(x);
        x = next;
    }
    c->len = len;

    matrix_layernorm(x, m->l_f_gamma, m->l_f_beta, 1e-5f);
    Matrix* last = matrix_create(1, D_MODEL);
    memcpy(last->data, x->data + (len - 1) * D_MODEL, D_MODEL * sizeof(float));
    Matrix* logits = matrix_mul(last, m->lm_head);
    matrix_free(last); matrix_free(x);
    return logits;
}

Matrix* model_step(int id, Model* m, KVCache* c) {
    if (c->len >= SEQ_LEN) return NULL;
    int pos = c->len;
    Matrix* x = matrix_create(1, D_MODEL);
    for (int j = 0; j < D_MODEL; j++)
        x->data[j] = m->wte->data[id * D_MODEL + j] + m->wpe->data[pos * D_MODEL + j];

    for (int l = 0; l < N_LAYERS; l++) {
        Matrix* next = step_block(x, &m->blocks[l], l, c);
        matrix_free(x);
        x = next;
    }

    matrix_layernorm(x, m->l_f_gamma, m->l_f_beta, 1e-5f);
    Matrix* logits = matrix_mul(x, m->lm_head);
    matrix_free(x);
    c->len++;
    return logits;
}
