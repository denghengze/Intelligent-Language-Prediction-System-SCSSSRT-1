#ifndef TRAIN_H
#define TRAIN_H

#include "backward.h"    
#include "optimizer.h"   

//训练循环结构：
//一条样本T+1个token，一个batch有B条样本
//总共epoch轮，每轮步数为总样本数/batch数上取整，余项b单独计算
//每一步更新一次参数，此为addam和学习率调度的依赖（total_steps）

typedef struct {
    float lr_max;          //峰值学习率
    float lr_min;          //余弦退火终点
    float weight_decay;    //AdamW 解耦权重衰减，填 0 表示不用 
    float clip_norm;       //全局梯度范数阈值，<=0 表示只测量不裁剪 
    float beta1, beta2;    //Adam 两个滑动平均的衰减率
    float eps;             //Adam 分母的防除零项
    int   warmup_steps;    //线性 warmup 步数 
    int   total_steps;     //总步数；<=0 时由 train_run 自动按 epochs 计算 
    int   batch_size;      //每批样本数 B
    int   log_every;       //每隔多少步打印一行，0 表示不打印 
    int   shuffle;         //每轮是否打乱样本顺序，1 打乱 / 0 顺序 
} TrainConfig;             //训练参数

typedef struct {
    AdamState*  adam;      //Adam 的参数，需要跨步保留
    TrainConfig cfg;
    int         step;      //已经完成的步数，从 0 开始
    float       last_lr;   //上一步用的学习率（打日志用）
    float       last_gn;   //上一步裁剪前的梯度范数（打日志用）
} TrainState;              //训练状态

//随机初始化整个模型
void   train_model_init(Model* m);

//释放单个模型
void   train_model_free(Model* m);

//学习率调度：线性 warmup + 余弦退火。step 从 1 开始 
float  train_lr(const TrainConfig* c, int step);

//全局 L2 范数裁剪 返回裁剪前的范数 max_norm<=0 时只测量不裁剪
//必须在整个 batch 的梯度都累加完之后、adam_step 之前调用
float  train_clip_norm(Model* m, Grads* g, float max_norm);

//一步训练：清零梯度 -> 整批反向 -> 裁剪 -> 更新参数，返回本批平均损失
float  train_step(Model* m, Grads* g, TrainState* ts,
                  const int* ids, int B, int T);

//跑 epochs 轮，ids 是 load_ids() 返回的一维数组，共 samples 条样本
//返回最后一轮的平均损失
float  train_run(Model* m, Grads* g, TrainState* ts,
                 const int* ids, int samples, int T, int epochs);

extern volatile int train_stop_requested;

void train_log(const char* fmt, ...);

#endif
