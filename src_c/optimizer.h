#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "backward.h"

#define PARAM_COUNT (5 + N_LAYERS * (9 + 3 * N_HEADS))

//参数矩阵和对应梯度的指针表，顺序固定，供优化器按顺序遍历
typedef struct {
    int n;
    Matrix* p[PARAM_COUNT];
    Matrix* g[PARAM_COUNT];
} ParamList;

//按固定顺序收集参数和梯度
void params_build(Model* m, Grads* g, ParamList* out);

//Adam优化器参数
typedef struct {
    Matrix* m[PARAM_COUNT];      //梯度的一阶矩
    Matrix* v[PARAM_COUNT];      //梯度的二阶矩
    int t;         //已经更新过多少步，用于偏差校正
} AdamState;

AdamState* adam_create(void);
void adam_free(AdamState* st);
void adam_step(Model* m, Grads* g, AdamState* st, float lr, float beta1, float beta2, float eps, float lamda);

#endif