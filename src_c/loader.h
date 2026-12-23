#ifndef LOADER_H
#define LOADER_H

#include "model.h"

void load_weights(Model* m, char* filename);//迁移权重
void free_model(Model* m);                  //释放load_weights矩阵

#endif