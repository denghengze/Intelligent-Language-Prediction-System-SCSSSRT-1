#ifndef MATRIX_H
#define MATRIX_H

//为了与pytorch更好地对接，源代码中整型变量均使用int声明，浮点型变量均使用float声明，而非常见的BF16

typedef struct{
    float* data;
    int rows;     
    int cols;     
}Matrix;


Matrix*matrix_create(int rows, int cols);                                       //新建矩阵

Matrix*matrix_zeros(int rows, int cols);                                        //新建零矩阵

Matrix*matrix_ones(int rows, int cols);                                         //新建全“1”矩阵

Matrix*matrix_random(int rows, int cols, float scale);                          //新建随机矩阵
/*
#include<time.h>

int main(void){
    strand((unsigned int)time(NULL));//传入当前时间
}

调用matrix_random时要把上述代码复制到源文件中，否则随机矩阵将始终固定
*/

Matrix*matrix_clone(Matrix* a);                                                 //新建相同矩阵

void matrix_free(Matrix* a);                                                    //矩阵空间释放
//着重强调，创建矩阵后一定要及时释放矩阵占用的空间，否则等着电脑爆炸吧
//着重强调，创建矩阵后一定要及时释放矩阵占用的空间，否则等着电脑爆炸吧
//着重强调，创建矩阵后一定要及时释放矩阵占用的空间，否则等着电脑爆炸吧

float matrix_get(Matrix* a, int i, int j);                                      //访问矩阵元素a(ij)

void matrix_set(Matrix* a, int i, int j, float v);                              //修改矩阵元素a(ij)

Matrix*matrix_add(Matrix* a, Matrix* b);                                        //矩阵加法

Matrix*matrix_sub(Matrix* a, Matrix* b);                                        //矩阵减法

Matrix*matrix_mul(Matrix* a, Matrix* b);                                        //矩阵乘法

Matrix*matrix_scale(Matrix* a, float s);                                        //矩阵数乘

Matrix*matrix_transpose(Matrix* a);                                             //矩阵转置

void matrix_add_inplace(Matrix* a, Matrix* b);                                  //矩阵加法(修改原矩阵)

void matrix_relu(Matrix* a);                                                    //ReLU激活函数

void matrix_softmax(Matrix* a);                                                 //softmax激活函数

void matrix_layernorm(Matrix* a, Matrix* gamma, Matrix* beta, float eps);       //层归一化
//gamma，beta均为[1*dimension_model]的向量，eps为某一极小值

void matrix_print(Matrix* a);                                                   //矩阵输出
//不要试图输出过大的矩阵

#endif

