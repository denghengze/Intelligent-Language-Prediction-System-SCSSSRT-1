#ifndef MODEL_H
#define MODEL_H
#include "matrix.h"
#include <stdlib.h>

#define SEQ_LEN 256                   //序列长度
#define D_MODEL 320                  //维度
#define N_HEADS 5                   //头数
#define D_HEAD (D_MODEL / N_HEADS)  // 单头维度
#define D_FF (D_MODEL*4)
#define TEMPERATURE 0.80
#define N_LAYERS 7   
#define VOCAB_SIZE 6000 // 词表大小

typedef struct {
    Matrix* Wq;
    Matrix* Wk;
    Matrix* Wv; 
} HeadWeights;                      //单头注意力机制权重

typedef struct {
    HeadWeights heads[N_HEADS]; 
    Matrix* Wo;
} MultiHeadAttention;               //多头注意力机制权重

typedef struct {
    Matrix* W1; // [D_MODEL, D_FF]
    Matrix* b1; // [1, D_FF]
    Matrix* W2; // [D_FF, D_MODEL]
    Matrix* b2; // [1, D_MODEL]
} FFNWeights;

typedef struct {
    MultiHeadAttention attn; // 多头注意力权重
    FFNWeights ffn;          // FFN 权重
    Matrix* L1_gamma;       // LayerNorm 1 的 gamma
    Matrix* L1_beta;        // LayerNorm 1 的 beta
    Matrix* L2_gamma;       // LayerNorm 2 的 gamma
    Matrix* L2_beta;        // LayerNorm 2 的 beta
} DecoderBlock;

typedef struct {
    Matrix* wte;             // word token embedding词嵌入[VOCAB_SIZE,D_MODEL]
    Matrix* wpe;             // word position embedding位置编码[SEQ_LEN,D_MODEL]
    DecoderBlock blocks[N_LAYERS]; // N层Block
    Matrix* l_f_gamma;      // 最终 LN 的gamma
    Matrix* l_f_beta;       // 最终 LN 的beta
    Matrix* lm_head;         // 输出投影[D_MODEL,VOCAB_SIZE]
} Model;

Matrix* single_head_attention(Matrix* x,HeadWeights* w,int apply_mask);         //单头注意力

Matrix*multi_head_attention(Matrix*x, MultiHeadAttention*w,int apply_mask);     //多头注意力

Matrix* ffn_forward(Matrix* x, FFNWeights* w);

Matrix* decoder_block_forward(Matrix* x, DecoderBlock* block);

Matrix* model_forward(int* x_ids, Model* m);

int sample_token(float* logits, int vocab_size, float temperature);             //温度采样函数

void test_attention(void);

#endif