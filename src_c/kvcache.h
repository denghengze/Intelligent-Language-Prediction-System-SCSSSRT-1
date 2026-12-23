#ifndef KVCACHE_H
#define KVCACHE_H

#include "model.h"

typedef struct {
    Matrix* K[N_LAYERS][N_HEADS];
    Matrix* V[N_LAYERS][N_HEADS];
    int len;
} KVCache;

void kv_init(KVCache* c);
void kv_free(KVCache* c);

Matrix* model_prefill(const int* ids, int len, Model* m, KVCache* c);

Matrix* model_step(int id, Model* m, KVCache* c);

#endif
