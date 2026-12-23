#include<stdio.h>
#include<math.h>
#include <stdlib.h>
#include <time.h> 
#include"matrix.h"
#include"model.h"


Matrix* single_head_attention(Matrix* x,HeadWeights* w,int apply_mask){
    Matrix*q = matrix_mul(x,(*w).Wq);
    Matrix*k = matrix_mul(x,(*w).Wk);
    Matrix*v = matrix_mul(x,(*w).Wv);
    
    float scale = 1.0f/sqrtf((float)D_HEAD);
    Matrix*k_t = matrix_transpose(k);
    Matrix*score = matrix_mul(q,k_t);
    Matrix*scaled_score = matrix_scale(score,scale);

    if(apply_mask){
        for(int i = 0;i < SEQ_LEN;i++){
            for(int j = i + 1;j < SEQ_LEN;j++) {
                matrix_set(scaled_score,i,j,-1e9f);
            }
        }
    } 
    matrix_softmax(scaled_score);
    Matrix*out = matrix_mul(scaled_score,v);

    matrix_free(q);
    matrix_free(k);
    matrix_free(v);
    matrix_free(k_t);
    matrix_free(score);
    matrix_free(scaled_score);
    
    return out;
}



Matrix*multi_head_attention(Matrix*x, MultiHeadAttention*w,int apply_mask){

    Matrix* concat = matrix_create(SEQ_LEN, D_MODEL);

    for (int h = 0; h < N_HEADS; h++) {
        Matrix* head_out = single_head_attention(x, &w->heads[h], apply_mask);
        for (int i = 0; i < SEQ_LEN; i++) {
            for (int j = 0; j < D_HEAD; j++) {
                matrix_set(concat, i, h * D_HEAD + j, matrix_get(head_out, i, j));
            }
        }
        matrix_free(head_out);
    }

    Matrix* out = matrix_mul(concat , w->Wo);

    matrix_free(concat);
    
    return out;
}


Matrix* ffn_forward(Matrix* x, FFNWeights* w) {

    Matrix* h = matrix_mul( x, w->W1 );
    for ( int i = 0 ; i < h->rows ; i++ ) {
        for ( int j = 0 ; j < h->cols ; j++ ) {
            float total = matrix_get( h, i, j ) + matrix_get( w->b1 , 0 , j );
            matrix_set( h, i , j , total );
        }
    }

    matrix_relu(h);

    Matrix* out = matrix_mul(h, w->W2);

    for( int i = 0 ; i < out->rows; i++ ) {
        for(int j = 0 ; j < out->cols ; j++){
            float total = matrix_get(out,i, j) + matrix_get(w->b2, 0, j);
            matrix_set(out, i, j, total);
        }
    }

    matrix_free(h);
    
    return out;
}

Matrix* decoder_block_forward(Matrix* x, DecoderBlock* block) {

    Matrix* x_save1 = matrix_clone(x);
    matrix_layernorm(x, block->L1_gamma, block->L1_beta, 1e-5f);
    Matrix* attn_out = multi_head_attention(x, &block->attn, 1);
    matrix_add_inplace(x_save1, attn_out);

    matrix_free(attn_out);

    Matrix* x_after_attn = x_save1;

    Matrix* x_save2 = matrix_clone(x_after_attn);
    matrix_layernorm(x_after_attn, block->L2_gamma, block->L2_beta,1e-5f);
    Matrix* ffn_out = ffn_forward(x_after_attn, &block->ffn);
    matrix_add_inplace(x_save2, ffn_out);
    
    matrix_free(x_after_attn);
    matrix_free(ffn_out);
    
    return x_save2;
}

Matrix* model_forward(int* x_ids, Model* m) {

    Matrix* x = matrix_zeros(SEQ_LEN, D_MODEL);
    
    for(int i = 0; i < SEQ_LEN; i++){
        int token_id = x_ids[i];
        for (int j = 0;j < D_MODEL; j++) {
            float val = matrix_get(m->wte, token_id, j) + matrix_get(m->wpe, i, j);
            matrix_set(x, i, j, val);
        }
    }

    for (int i = 0; i < N_LAYERS; i++) {
        Matrix* next_x = decoder_block_forward(x,&m->blocks[i]);
        matrix_free(x);
        x = next_x;
    }
    

    matrix_layernorm(x, m->l_f_gamma,m->l_f_beta, 1e-5f);
    Matrix* logits = matrix_mul(x, m->lm_head);

    matrix_free(x);
    
    return logits;
}


int sample_token(float* logits, int vocab_size, float temperature){
    float max_val = logits[0];
    int max_idx = 0;
    for(int i = 1; i < vocab_size; i++){
        if (logits[i] > max_val) {
            max_val = logits[i];
            max_idx = i;
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        logits[i] = expf((logits[i] - max_val) / temperature);
        sum += logits[i];
    }
    
    for (int i = 0; i < vocab_size; i++) {
        logits[i] /= sum;
    }

    float r = (float)rand() / RAND_MAX;
    float cum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        cum += logits[i];
        if (r<cum) {
            return i;
        }
    }
    return max_idx; 

}