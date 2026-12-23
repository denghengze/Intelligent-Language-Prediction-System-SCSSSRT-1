#include"matrix.h"
#include<stdlib.h>
#include<math.h>
#include<stdio.h>
#include<string.h>

//矩阵运算的定义采用一维连续存储法
//出于个人习惯，源代码中摒弃使用"a->"的表述，而是使用"(*a)."等价替代
//为了与pytorch更好地对接，源代码中整型变量均使用int声明，浮点型变量均使用float声明
//由于二维数组大小必须在编译期固定且不能二次修改，同时介于C语言有限的栈空间，当矩阵参数过大时容易直接导致栈溢出，故此处不采用二维数组定义矩阵运算
//由于二重指针的内存极度分散，CPU缓存命中率极低，极大程度降低矩阵运算的速度，就运行效率而言此处不与采用二重指针定义矩阵运算

//新建矩阵
Matrix*matrix_create(int rows,int cols){
    Matrix*m = (Matrix*)malloc(sizeof(Matrix));
    if(m == NULL){
        printf("matrix_create: 结构体内存分配失败\n");
        return NULL;
    }
    (*m).rows = rows;
    (*m).cols = cols;
    (*m).data = (float*)malloc(rows*cols*sizeof(float));
    if((*m).data == NULL){
        printf("matrix_create: 数据内存分配失败\n");
        free(m);
        return NULL;
    }
    return m;
}

//新建零矩阵
Matrix*matrix_zeros(int rows,int cols){
    Matrix*m = matrix_create(rows, cols);
    memset((*m).data, 0, rows*cols*sizeof(float));
    return m;
}

//新建全“1”矩阵
Matrix*matrix_ones(int rows,int cols){
    Matrix*m = matrix_create(rows, cols);
    int n = rows*cols;
    for(int i = 0; i < n; i++){
        (*m).data[i] = 1.0f;
    }
    return m;
}

//新建随机矩阵
Matrix*matrix_random(int rows,int cols,float scale){
    Matrix*m = matrix_create(rows, cols);
    int n = rows*cols;
    for(int i = 0; i < n; i+= 2){
        float u1 = (float)rand()/RAND_MAX;
        float u2 = (float)rand()/RAND_MAX;
        float radius = sqrtf(-2.0f*logf(u1+1e-9f));
        float angle = 2.0f*M_PI*u2;
        float z1 = radius*cosf(angle);
        float z2 = radius*sinf(angle);
    
        m->data[i] = z1*scale; 
        if(i + 1 < n){
            (*m).data[i+1] = z2*scale;
        }
    }
    return m;
}

//新建相同矩阵
Matrix*matrix_clone(Matrix*a){
    Matrix*m = matrix_create((*a).rows, (*a).cols);
    memcpy(m->data,(*a).data,(*a).rows*(*a).cols*sizeof(float));
    return m;
}

//矩阵空间释放
void matrix_free(Matrix*a){
    if(a == NULL) {
        return;
    }
    free((*a).data);
    free(a);
}

//访问矩阵元素a(ij)
float matrix_get(Matrix*a,int i,int j){
    return (*a).data[i*((*a).cols)+j];
}

//修改矩阵元素a(ij)
void matrix_set(Matrix*a,int i,int j,float v){
    (*a).data[i*((*a).cols)+j] = v;
}

//矩阵加法
Matrix*matrix_add(Matrix*a,Matrix*b){
    if((*a).rows != (*b).rows||(*a).cols != (*b).cols){
        printf("matrix_add: 维度不匹配\n");
        return NULL;
    }
    Matrix*c = matrix_create((*a).rows,(*a).cols);
    int n = (*a).rows*(*a).cols;
    for(int i = 0; i < n; i++){
        c->data[i] = (*a).data[i]+(*b).data[i];
    }
    return c;
}

//矩阵减法
Matrix*matrix_sub(Matrix*a,Matrix*b){
    if((*a).rows != (*b).rows||(*a).cols != (*b).cols){
        printf("matrix_sub: 维度不匹配\n");
        return NULL;
    }
    Matrix*c = matrix_create((*a).rows,(*a).cols);
    int n = (*a).rows*(*a).cols;
    for(int i = 0; i < n; i++){
        c->data[i] = (*a).data[i]-(*b).data[i];
    }
    return c;
}

//矩阵乘法
Matrix*matrix_mul(Matrix*a,Matrix*b){
    if ((*a).cols != (*b).rows) {
        printf("matrix_mul: 维度不匹配\n");
        return NULL;
    }
    int M = (*a).rows;
    int K = (*a).cols;
    int N = (*b).cols;
    Matrix*c = matrix_zeros(M,N);
    for(int i = 0; i < M; i++){
        for(int k = 0; k < K; k++){
            float aik = a->data[i*K + k];
            for(int j = 0; j < N; j++){
                (*c).data[i*N + j] += aik * (*b).data[k*N + j];
            }
        }
    }

    return c;
}

//矩阵数乘
Matrix*matrix_scale(Matrix*a,float s){
    Matrix*c = matrix_create((*a).rows,(*a).cols);
    int n = (*a).rows*(*a).cols;
    for(int i = 0;i < n;i++) {
        (*c).data[i] = (*a).data[i]*s;
    }
    return c;
}

//矩阵转置
Matrix*matrix_transpose(Matrix*a){
    Matrix*c = matrix_create((*a).cols, (*a).rows);
    for(int i = 0; i < (*a).rows; i++){
        for(int j = 0; j < (*a).cols; j++){
            (*c).data[j*(*a).rows+i] = (*a).data[i*(*a).cols+j];
        }
    }
    return c;
}

 //矩阵加法(修改原矩阵)
void matrix_add_inplace(Matrix*a,Matrix*b){
    if(a->rows != b->rows || a->cols != b->cols){
        printf("matrix_add_inplace:维度不匹配");
        return;
    }
    int n = (*a).rows * (*a).cols;
    for(int i = 0; i < n; i++){
        (*a).data[i] += (*b).data[i];
    }
}

//ReLU激活函数
void matrix_relu(Matrix*a){
    int n = (*a).rows*(*a).cols;
    for(int i = 0; i < n; i++){
        if ((*a).data[i] < 0){
            (*a).data[i] = 0;
        }
    }
}

//softmax激活函数
void matrix_softmax(Matrix*a){
    for(int i = 0;i < (*a).rows;i++){
        float*row = (*a).data+i*(*a).cols;
        float max_val = row[0];
        for(int j = 1; j < (*a).cols; j++){
            if(row[j] > max_val){
                max_val = row[j];
            }
        }
        float sum = 0.0f;
        for(int j = 0;j < (*a).cols;j++){
            row[j] = expf(row[j] - max_val);
            sum += row[j];
        }
        for(int j = 0;j < (*a).cols;j++){
            row[j] = row[j]/sum;
        }
    }
}

//层归一化
void matrix_layernorm(Matrix*a,Matrix*gamma,Matrix*beta,float eps) {
    for(int i = 0;i < (*a).rows;i++){
        float*row = (*a).data + i*(*a).cols;
        float mean = 0.0f;
        for(int j = 0; j < (*a).cols; j++){
            mean += row[j];
        }
        mean = mean/(*a).cols;
        float var = 0.0f;
        for(int j = 0; j < (*a).cols; j++){
            float diff = row[j] - mean;
            var += diff*diff;
        }
        var = var/(*a).cols;
        float inv_std = 1.0f / sqrtf(var + eps);
        for (int j = 0; j < a->cols; j++) {
            row[j] = (row[j] - mean)*inv_std*(*gamma).data[j] + (*beta).data[j];
        }
    }
}

//矩阵输出
void matrix_print(Matrix*a){
    if(a == NULL){
        printf("(NULL)\n");
        return;
    }
    printf("[%d * %d]\n", (*a).rows, (*a).cols);
    for(int i = 0; i < (*a).rows; i++){
        for(int j = 0; j < (*a).cols; j++){
            printf("%10.4f ", matrix_get(a, i, j));
        }
        printf("\n");
    }
    printf("\n");
}

