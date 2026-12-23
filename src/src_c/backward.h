#ifndef BACKWARD_H
#define BACKWARD_H
#include "model.h"

typedef struct {
    Matrix* L1_gamma;          // [1, D]
    Matrix* L1_beta;           // [1, D]
    Matrix* Wq[N_HEADS];       // [D, D_HEAD]
    Matrix* Wk[N_HEADS];       // [D, D_HEAD]
    Matrix* Wv[N_HEADS];       // [D, D_HEAD]
    Matrix* Wo;                // [D, D]
    Matrix* L2_gamma;          // [1, D]
    Matrix* L2_beta;           // [1, D]
    Matrix* W1;                // [D, D_FF]
    Matrix* b1;                // [1, D_FF]
    Matrix* W2;                // [D_FF, D]
    Matrix* b2;                // [1, D]
} BlockGrad;//每一层的梯度

typedef struct {
    Matrix* wte;               // [V, D]
    Matrix* wpe;               // [SEQ_LEN, D]
    BlockGrad blocks[N_LAYERS];
    Matrix* l_f_gamma;         // [1, D]
    Matrix* l_f_beta;          // [1, D]
    Matrix* lm_head;           // [D, V]
} Grads;//整体梯度

//对外接口

Grads* grads_create(void);     // 申请一套全零梯度
void   grads_free(Grads* g);   // 释放整套梯度
void   grads_zero(Grads* g);   // 全部清零（每轮开始前调用）

float   backward(const int* ids, int T, Model* m, Grads* g);//单个训练实例
float   backward_batch(const int* ids, int B, int T, Model* m, Grads* g);//批训练
float   get_loss(const int* ids, int T, Model* m);//获取单样本损失
Matrix* get_logits(const int* ids, int T, Model* m);//获取单样本logits，返回 [T,V]，调用方负责free

#endif