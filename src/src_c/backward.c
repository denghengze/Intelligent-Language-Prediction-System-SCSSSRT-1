#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "backward.h"
#define LN_EPS 1.0e-5f//归一化防除零

//1.梯度容器

static Matrix* grad_mat(int rows, int cols) {
    return matrix_zeros(rows, cols);
}//申请全零梯度矩阵

Grads* grads_create(void) {
    Grads* g = (Grads*)malloc(sizeof(Grads));
    if (g == NULL) {
        printf("grads_create: 内存分配失败\n");
        return NULL;
    }

    g->wte = grad_mat(VOCAB_SIZE, D_MODEL);
    g->wpe = grad_mat(SEQ_LEN, D_MODEL);

    for (int l = 0; l < N_LAYERS; l++) {
        BlockGrad* gb = &g->blocks[l];
        gb->L1_gamma = grad_mat(1, D_MODEL);
        gb->L1_beta = grad_mat(1, D_MODEL);
        for (int h = 0; h < N_HEADS; h++) {
            gb->Wq[h] = grad_mat(D_MODEL, D_HEAD);
            gb->Wk[h] = grad_mat(D_MODEL, D_HEAD);
            gb->Wv[h] = grad_mat(D_MODEL, D_HEAD);
        }
        gb->Wo = grad_mat(D_MODEL, D_MODEL);
        gb->L2_gamma = grad_mat(1, D_MODEL);
        gb->L2_beta = grad_mat(1, D_MODEL);
        gb->W1 = grad_mat(D_MODEL, D_FF);
        gb->b1 = grad_mat(1, D_FF);
        gb->W2 = grad_mat(D_FF, D_MODEL);
        gb->b2 = grad_mat(1, D_MODEL);
    }

    g->l_f_gamma = grad_mat(1, D_MODEL);
    g->l_f_beta = grad_mat(1, D_MODEL);
    g->lm_head = grad_mat(D_MODEL, VOCAB_SIZE);

    return g;
}//申请对应模型参数的梯度矩阵

void grads_free(Grads* g) {
    if (g == NULL) {
        return;
    }

    matrix_free(g->wte);
    matrix_free(g->wpe);

    for (int l = 0; l < N_LAYERS; l++) {
        BlockGrad* gb = &g->blocks[l];
        matrix_free(gb->L1_gamma);
        matrix_free(gb->L1_beta);
        for (int h = 0; h < N_HEADS; h++) {
            matrix_free(gb->Wq[h]);
            matrix_free(gb->Wk[h]);
            matrix_free(gb->Wv[h]);
        }
        matrix_free(gb->Wo);
        matrix_free(gb->L2_gamma);
        matrix_free(gb->L2_beta);
        matrix_free(gb->W1);
        matrix_free(gb->b1);
        matrix_free(gb->W2);
        matrix_free(gb->b2);
    }

    matrix_free(g->l_f_gamma);
    matrix_free(g->l_f_beta);
    matrix_free(g->lm_head);
    free(g);
}//释放梯度矩阵

//将申请的梯度矩阵清零
static void mat_zero(Matrix* a) {
    memset(a->data, 0, (size_t)a->rows * (size_t)a->cols * sizeof(float));
}

void grads_zero(Grads* g) {
    if (g == NULL) {
        return;
    }

    mat_zero(g->wte);
    mat_zero(g->wpe);

    for (int l = 0; l < N_LAYERS; l++) {
        BlockGrad* gb = &g->blocks[l];
        mat_zero(gb->L1_gamma);
        mat_zero(gb->L1_beta);
        for (int h = 0; h < N_HEADS; h++) {
            mat_zero(gb->Wq[h]);
            mat_zero(gb->Wk[h]);
            mat_zero(gb->Wv[h]);
        }
        mat_zero(gb->Wo);
        mat_zero(gb->L2_gamma);
        mat_zero(gb->L2_beta);
        mat_zero(gb->W1);
        mat_zero(gb->b1);
        mat_zero(gb->W2);
        mat_zero(gb->b2);
    }

    mat_zero(g->l_f_gamma);
    mat_zero(g->l_f_beta);
    mat_zero(g->lm_head);
}

//2.需要用到的算子和工具

static void acc_atb(Matrix* dst, Matrix* a, Matrix* b) {
    Matrix* at = matrix_transpose(a);
    Matrix* prod = matrix_mul(at, b);       // [K,N]
    matrix_add_inplace(dst, prod);
    matrix_free(at);
    matrix_free(prod);
}//矩阵求导算子

static void col_sum_acc(Matrix* acc, Matrix* src) {
    int R = src->rows;
    int C = src->cols;
    for (int i = 0; i < R; i++) {
        const float* row = src->data + (size_t)i * C;
        for (int j = 0; j < C; j++) {
            acc->data[j] += row[j];
        }
    }
}//对偏置b求导按行累加

// 把 a 的第 c0 列开始的 cols 列拷贝出来       out:[T,cols]  a:[T,A_cols]
static void copy_cols(Matrix* out, Matrix* a, int c0) {
    int T = a->rows;
    int cols = out->cols;
    for (int i = 0; i < T; i++) {
        memcpy(out->data + (size_t)i * cols,
               a->data + (size_t)i * a->cols + c0,
               (size_t)cols * sizeof(float));
    }
}//多头注意力拼接

// 把 src 写入 dst 的第 c0 列开始处            dst:[T,D]  src:[T,src_cols]
static void write_cols(Matrix* dst, Matrix* src, int c0) {
    int T = dst->rows;
    int cols = src->cols;
    for (int i = 0; i < T; i++) {
        memcpy(dst->data + (size_t)i * dst->cols + c0,
               src->data + (size_t)i * cols,
               (size_t)cols * sizeof(float));
    }
}//多头注意力拼接

//3.层归一化的前向和反向
static Matrix* ln_forward(Matrix* x, Matrix* gamma, Matrix* beta, Matrix* xhat, float* rstd) {
    int T = x->rows;
    int D = x->cols;
    Matrix* y = matrix_create(T, D);

    for (int i = 0; i < T; i++) {
        const float* xr = x->data + (size_t)i * D;
        float* xh = xhat->data + (size_t)i * D;
        float* yr = y->data + (size_t)i * D;

        //均值
        float mean = 0.0f;
        for (int j = 0; j < D; j++) {
            mean += xr[j];
        }
        mean = mean / (float)D;

        //方差
        float var = 0.0f;
        for (int j = 0; j < D; j++) {
            float diff = xr[j] - mean;
            var += diff * diff;
        }
        var = var / (float)D;

        //标准差
        float inv_std = 1.0f / sqrtf(var + LN_EPS);
        rstd[i] = inv_std;

        //归一化 + 缩放平移
        for (int j = 0; j < D; j++) {
            float v = (xr[j] - mean) * inv_std;
            xh[j] = v;
            yr[j] = v * gamma->data[j] + beta->data[j];
        }
    }
    return y;
}//前向

//返回 dx:[T,D]，并把 dgamma、dbeta 累加到 dgamma_acc / dbeta_acc
static Matrix* ln_backward(Matrix* dy, Matrix* xhat, const float* rstd, Matrix* gamma,
                           Matrix* dgamma_acc, Matrix* dbeta_acc) {
    int T = dy->rows;
    int D = dy->cols;
    Matrix* dx = matrix_create(T, D);

    for (int i = 0; i < T; i++) {
        const float* g = dy->data + (size_t)i * D;
        const float* xh = xhat->data + (size_t)i * D;
        float* xr = dx->data + (size_t)i * D;

        //累加 dgamma / dbeta，算求和项
        float sum1 = 0.0f;     //dxhat求和
        float sum2 = 0.0f;     //dxhat · xhat求和
        for (int j = 0; j < D; j++) {
            dgamma_acc->data[j] += g[j] * xh[j];
            dbeta_acc->data[j] += g[j];
            float dxh = g[j] * gamma->data[j];
            sum1 += dxh;
            sum2 += dxh * xh[j];
        }

        //写回 dx
        float inv = rstd[i];
        float m1 = sum1 / (float)D;
        float m2 = sum2 / (float)D;
        for (int j = 0; j < D; j++) {
            float dxh = g[j] * gamma->data[j];
            xr[j] = inv * (dxh - m1 - xh[j] * m2);
        }
    }
    return dx;
}

//4.保存前向的中间结果
typedef struct {
    Matrix* xhat1;        //[T,D]   第一次层归一化的归一化结果
    float*  rstd1;        //[T]     第一次层归一化的 1/标准差
    Matrix* h1;           //[T,D]   第一次层归一化的输出
    Matrix* q[N_HEADS];   //[T,Dh]  每个头的 Query
    Matrix* k[N_HEADS];   //[T,Dh]  每个头的 Key
    Matrix* v[N_HEADS];   //[T,Dh]  每个头的 Value
    Matrix* p[N_HEADS];   //[T,T]   每个头的注意力权重（softmax 之后）
    Matrix* concat;       //[T,D]   各头输出拼接
    Matrix* attn_out;     //[T,D]   注意力子层的输出（乘完 Wo）
    Matrix* xhat2;        //[T,D]   第二次层归一化的归一化结果
    float*  rstd2;        //[T]
    Matrix* h2;           //[T,D]   第二次层归一化的输出
    Matrix* u;            //[T,F]   FFN 第一层线性输出（ReLU 之前）
    Matrix* r;            //[T,F]   ReLU 之后的激活
    Matrix* ffn_out;      //[T,D]   FFN 子层的输出
} BlockAct;//每一层

typedef struct {
    BlockAct b[N_LAYERS];
    Matrix* xhat_f;       //[T,D]   最终层归一化的归一化结果
    float*  rstd_f;       //[T]
    Matrix* hf;           //[T,D]   最终层归一化的输出
    Matrix* logits;       //[T,V]   输出投影
} Act;//整体

//前向矩阵的创建、清零

static void act_create(Act* A, int T) {
    memset(A, 0, sizeof(Act));
    for (int l = 0; l < N_LAYERS; l++) {
        BlockAct* a = &A->b[l];
        a->xhat1 = matrix_zeros(T, D_MODEL);
        a->rstd1 = (float*)malloc((size_t)T * sizeof(float));
        for (int h = 0; h < N_HEADS; h++) {
            a->q[h] = NULL;
            a->k[h] = NULL;
            a->v[h] = NULL;
            a->p[h] = NULL;
        }
        a->concat = matrix_zeros(T, D_MODEL);
        a->xhat2 = matrix_zeros(T, D_MODEL);
        a->rstd2 = (float*)malloc((size_t)T * sizeof(float));
    }
    A->xhat_f = matrix_zeros(T, D_MODEL);
    A->rstd_f = (float*)malloc((size_t)T * sizeof(float));
}

static void act_free(Act* A) {
    for (int l = 0; l < N_LAYERS; l++) {
        BlockAct* a = &A->b[l];
        matrix_free(a->xhat1);
        free(a->rstd1);
        matrix_free(a->h1);
        for (int h = 0; h < N_HEADS; h++) {
            matrix_free(a->q[h]);
            matrix_free(a->k[h]);
            matrix_free(a->v[h]);
            matrix_free(a->p[h]);
        }
        matrix_free(a->concat);
        matrix_free(a->attn_out);
        matrix_free(a->xhat2);
        free(a->rstd2);
        matrix_free(a->h2);
        matrix_free(a->u);
        matrix_free(a->r);
        matrix_free(a->ffn_out);
    }
    matrix_free(A->xhat_f);
    free(A->rstd_f);
    matrix_free(A->hf);
    matrix_free(A->logits);
}

//5.前向传播并保存中间结果

static void forward_all(const int* ids, int T, Model* m, Act* A) {
    int D = D_MODEL;
    float scale = 1.0f / sqrtf((float)D_HEAD);   /* 注意：D_HEAD 是 int，先转 float 再开方 */

    //词嵌入 + 位置编码
    Matrix* X = matrix_create(T, D);
    for (int i = 0; i < T; i++) {
        for (int j = 0; j < D; j++) {
            X->data[(size_t)i * D + j] =
                m->wte->data[(size_t)ids[i] * D + j] + m->wpe->data[(size_t)i * D + j];
        }
    }

    //逐层前向
    for (int l = 0; l < N_LAYERS; l++) {
        DecoderBlock* w = &m->blocks[l];
        BlockAct* a = &A->b[l];

        //层归一化 1
        a->h1 = ln_forward(X, w->L1_gamma, w->L1_beta, a->xhat1, a->rstd1);

        //多头注意力
        for (int h = 0; h < N_HEADS; h++) {
            HeadWeights* hw = &w->attn.heads[h];

            //Q = X·Wq, K = X·Wk, V = X·Wv
            a->q[h] = matrix_mul(a->h1, hw->Wq);
            a->k[h] = matrix_mul(a->h1, hw->Wk);
            a->v[h] = matrix_mul(a->h1, hw->Wv);

            //得分
            Matrix* kt = matrix_transpose(a->k[h]);
            Matrix* s = matrix_mul(a->q[h], kt);
            matrix_free(kt);
            for (int n = 0; n < T * T; n++) {
                s->data[n] *= scale;
            }

            //因果掩码
            for (int i = 0; i < T; i++) {
                for (int j = i + 1; j < T; j++) {
                    s->data[(size_t)i * T + j] = -1e9f;
                }
            }

            //softmax 得到注意力权重 p
            matrix_softmax(s);
            a->p[h] = s;

            //每个头的输出 = p·V
            Matrix* o = matrix_mul(a->p[h], a->v[h]);
            write_cols(a->concat, o, h * D_HEAD);
            matrix_free(o);
        }

        //多头输出拼接后过 Wo
        a->attn_out = matrix_mul(a->concat, w->attn.Wo);

        //残差相加：X = X + attn_out
        Matrix* X1 = matrix_add(X, a->attn_out);
        matrix_free(X);
        X = X1;

        //层归一化 2
        a->h2 = ln_forward(X, w->L2_gamma, w->L2_beta, a->xhat2, a->rstd2);

        //前馈网络
        //u = h2·W1 + b1
        a->u = matrix_mul(a->h2, w->ffn.W1);
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < D_FF; j++) {
                a->u->data[(size_t)i * D_FF + j] += w->ffn.b1->data[j];
            }
        }

        //r = relu(u)
        a->r = matrix_clone(a->u);
        matrix_relu(a->r);

        //ffn_out = r·W2 + b2
        a->ffn_out = matrix_mul(a->r, w->ffn.W2);
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < D; j++) {
                a->ffn_out->data[(size_t)i * D + j] += w->ffn.b2->data[j];
            }
        }

        //残差相加：X = X + ffn_out
        Matrix* X2 = matrix_add(X, a->ffn_out);
        matrix_free(X);
        X = X2;
    }

    //最终层归一化
    A->hf = ln_forward(X, m->l_f_gamma, m->l_f_beta, A->xhat_f, A->rstd_f);

    //输出投影 logits = hf·lm_head
    A->logits = matrix_mul(A->hf, m->lm_head);

    matrix_free(X);
}

//6.计算交叉熵和dlogits

static float loss_and_dlogits(Act* A, const int* target, int T, Matrix* dlogits, float scale) {
    int V = VOCAB_SIZE;
    float loss = 0.0f;

    for (int i = 0; i < T; i++) {
        const float* row = A->logits->data + (size_t)i * V;
        float* drow = dlogits->data + (size_t)i * V;

        //先减去最大值，避免 expf 溢出
        float mx = row[0];
        for (int j = 1; j < V; j++) {
            if (row[j] > mx) mx = row[j];
        }

        //求 exp 与和
        float sum = 0.0f;
        for (int j = 0; j < V; j++) {
            float e = expf(row[j] - mx);
            drow[j] = e;
            sum += e;
        }

        //归一化，此时 drow 就是 softmax 概率 p
        float inv_sum = 1.0f / sum;
        for (int j = 0; j < V; j++) {
            drow[j] *= inv_sum;
        }

        //损失：-log p[y] = -(logit_y - max - log(sum))
        int y = target[i];
        loss += -((row[y] - mx) - logf(sum));//控制数值不上溢

        //梯度：p - onehot，再乘缩放系数
        drow[y] -= 1.0f;
        for (int j = 0; j < V; j++) {
            drow[j] *= scale;
        }
    }

    return loss / (float)T;
}

//7.单层反向传播

static Matrix* block_backward(Matrix* dout, DecoderBlock* w, BlockGrad* gb, BlockAct* a) {
    int T = dout->rows;
    int D = D_MODEL;
    float scale = 1.0f / sqrtf((float)D_HEAD);

    //FFN反向

    Matrix* df = matrix_clone(dout);

    acc_atb(gb->W2, a->r, df);
    col_sum_acc(gb->b2, df);

    Matrix* w2t = matrix_transpose(w->ffn.W2);
    Matrix* dr = matrix_mul(df, w2t);
    matrix_free(w2t);
    matrix_free(df);

    //relu反向
    Matrix* du = matrix_create(T, D_FF);
    for (int i = 0; i < T * D_FF; i++) {
        du->data[i] = (a->u->data[i] > 0.0f) ? dr->data[i] : 0.0f;
    }
    matrix_free(dr);                                                    
    acc_atb(gb->W1, a->h2, du);
    col_sum_acc(gb->b1, du);

    Matrix* w1t = matrix_transpose(w->ffn.W1);
    Matrix* dh2 = matrix_mul(du, w1t);
    matrix_free(w1t);
    matrix_free(du);

    //LN2反向和残差连接
    Matrix* dX1 = ln_backward(dh2, a->xhat2, a->rstd2, w->L2_gamma, gb->L2_gamma, gb->L2_beta);
    matrix_add_inplace(dX1, dout);
    matrix_free(dh2);
    
    //注意力模块反向

    acc_atb(gb->Wo, a->concat, dX1);//dattn_out = dX1
    Matrix* wot = matrix_transpose(w->attn.Wo);
    Matrix* dconcat = matrix_mul(dX1, wot);
    matrix_free(wot);

    //多头
    Matrix* dh1 = matrix_zeros(T, D);               //[T, D]
    for(int h = 0; h < N_HEADS; h++){
        Matrix* dO = matrix_create(T, D_HEAD);      //[T, D_HEAD]
        copy_cols(dO, dconcat, h * D_HEAD);    

        Matrix* pt = matrix_transpose(a->p[h]);
        Matrix* vt = matrix_transpose(a->v[h]);
        Matrix* dv = matrix_mul(pt, dO);             //[T, D_HEAD]
        Matrix* dp = matrix_mul(dO, vt);             //[T, T]
        matrix_free(pt);
        matrix_free(vt);

        //softmax反向
        Matrix* ds = matrix_create(T, T);             //[T, T]
        for(int i = 0; i < T; i++){
            float dot = 0.0f;
            for(int j = 0; j < T; j++) {
                dot += a->p[h]->data[(size_t)i * T + j] * dp->data[(size_t)i * T + j];
            }
            for(int j = 0; j < T; j++) {
                ds->data[(size_t)i * T + j] = a->p[h]->data[(size_t)i * T + j] * (dp->data[(size_t)i * T + j] - dot) * scale;
            }
        }
        matrix_free(dO);
        matrix_free(dp);

        Matrix* dsT = matrix_transpose(ds);
        Matrix* dq = matrix_mul(ds, a->k[h]);         //[T, D_HEAD]
        Matrix* dk = matrix_mul(dsT, a->q[h]);        //[T, D_HEAD]
        matrix_free(ds);
        matrix_free(dsT);

        //累加Wq, Wk, Wv的梯度
        acc_atb(gb->Wq[h], a->h1, dq);
        acc_atb(gb->Wk[h], a->h1, dk);
        acc_atb(gb->Wv[h], a->h1, dv);

        //累加dh1
        Matrix* wqt = matrix_transpose(w->attn.heads[h].Wq);
        Matrix* wkt = matrix_transpose(w->attn.heads[h].Wk);
        Matrix* wvt = matrix_transpose(w->attn.heads[h].Wv);

        Matrix* t1 = matrix_mul(dq, wqt); matrix_add_inplace(dh1, t1); matrix_free(t1);
        Matrix* t2 = matrix_mul(dk, wkt); matrix_add_inplace(dh1, t2); matrix_free(t2);
        Matrix* t3 = matrix_mul(dv, wvt); matrix_add_inplace(dh1, t3); matrix_free(t3);

        matrix_free(wqt);
        matrix_free(wkt);
        matrix_free(wvt);

        matrix_free(dq);
        matrix_free(dk);
        matrix_free(dv);
    }
    matrix_free(dconcat);
    
    //LN1反向和残差连接
    Matrix* dX0 = ln_backward(dh1, a->xhat1, a->rstd1, w->L1_gamma, gb->L1_gamma, gb->L1_beta);
    matrix_add_inplace(dX0, dX1);
    matrix_free(dX1);
    matrix_free(dh1);

    return dX0;
}

//8.整体反向

static void backward_all(const int* ids, int T, Model* m, Grads* g, Act* A, Matrix* dlogits) {
    
    //最终LN和词表映射的反向

    Matrix* lm_headT = matrix_transpose(m->lm_head);
    Matrix* dhf=matrix_mul(dlogits, lm_headT);
    matrix_free(lm_headT);
    acc_atb(g->lm_head, A->hf, dlogits);
    Matrix* dX = ln_backward(dhf, A->xhat_f, A->rstd_f, m->l_f_gamma, g->l_f_gamma, g->l_f_beta);
    matrix_free(dhf);
    
    //逐层反向

    for(int l= N_LAYERS-1; l>=0; l--) {
        Matrix* dX_pre = block_backward(dX, &m->blocks[l], &g->blocks[l], &A->b[l]);
        matrix_free(dX);
        dX = dX_pre;
    }

    //词嵌入和位置编码的梯度累加

    for(int i=0; i<T; i++) {
        int id = ids[i];
        for(int j=0; j<D_MODEL; j++) {
            g->wte->data[(size_t)id * D_MODEL + j] += dX->data[(size_t)i * D_MODEL + j];
            g->wpe->data[(size_t)i * D_MODEL + j] += dX->data[(size_t)i * D_MODEL + j];
        }
    }
    matrix_free(dX);
}

//9.整体训练接口

static float run(const int* ids, int T, Model* m, Grads* g, float scale) {//单样本训练
    Act A;
    act_create(&A, T);
    forward_all(ids, T, m, &A);//前向并把中间结果存进 A

    Matrix* dlogits = matrix_create(T, VOCAB_SIZE);
    float loss = loss_and_dlogits(&A, ids + 1, T, dlogits, scale);//ids+1: 每个位置的下一个token是正确标注

    backward_all(ids, T, m, g, &A, dlogits);//整体反向，梯度累加进 g

    matrix_free(dlogits);
    act_free(&A);
    return loss;
}

//单样本训练

float backward(const int* ids, int T, Model* m, Grads* g) {
    //ids: 一维int数组，长度 T+1；值域 [0, VOCAB_SIZE)
    if (T <= 0 || T > SEQ_LEN) {
        printf("backward: T 必须在 1..SEQ_LEN 之间\n");
        return 0.0f;
    }
    if (g == NULL) {
        printf("backward: g 不能为 NULL\n");
        return 0.0f;
    }
    return run(ids, T, m, g, 1.0f / (float)T);
}

//批训练

float backward_batch(const int* ids, int B, int T, Model* m, Grads* g) {
    //ids: 一维int数组，长度 B*(T+1)；第 b 个样本占 ids[b*(T+1) .. b*(T+1)+T]
    if (T <= 0 || T > SEQ_LEN || B <= 0) {
        printf("backward_batch: 参数不合法\n");
        return 0.0f;
    }
    if (g == NULL) {
        printf("backward_batch: g 不能为 NULL\n");
        return 0.0f;
    }
    float scale = 1.0f / ((float)T * (float)B);//J=averageLoss,每个参数的梯度都在批次中平均
    float total = 0.0f;
    for (int b = 0; b < B; b++) {
        total += run(ids + (size_t)b * (T + 1), T, m, g, scale);
    }
    return total / (float)B;
}

float get_loss(const int* ids, int T, Model* m) {//获取单样本损失
    if (T <= 0 || T > SEQ_LEN) {
        printf("get_loss: T 必须在 1..SEQ_LEN 之间\n");
        return 0.0f;
    }

    Act A;
    act_create(&A, T);
    forward_all(ids, T, m, &A);

    Matrix* dlogits = matrix_create(T, VOCAB_SIZE);
    float loss = loss_and_dlogits(&A, ids + 1, T, dlogits, 1.0f / (float)T);
    matrix_free(dlogits);//dlogits用完即弃，调用loss_and_dlogits仅用来算损失
    act_free(&A);
    
    return loss;
}

Matrix* get_logits(const int* ids, int T, Model* m) {//获取单样本logits，返回 [T, VOCAB_SIZE]，由调用方free
    //仅做前向传播，第T个token无需预测，故ids长度仅需为T
    if (T <= 0 || T > SEQ_LEN) {
        printf("get_logits: T 必须在 1..SEQ_LEN 之间\n");
        return NULL;
    }
    Act A;
    act_create(&A, T);
    forward_all(ids, T, m, &A);

    Matrix* logits = A.logits;
    A.logits = NULL;
    act_free(&A);

    return logits;
}