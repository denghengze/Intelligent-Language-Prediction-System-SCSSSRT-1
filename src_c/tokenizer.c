#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#ifdef _WIN32
#include <windows.h>//引入windows api做GBK解码
#endif

#include "vocab_dict.h"
#define HASH_SIZE 12289

typedef struct {
    const char *key;
    int len;
    int id;
} Hash;

static Hash table[HASH_SIZE];
//djb2哈希函数
static unsigned int hash_str(const char*s, int n){
    unsigned int h = 5381;
    for ( int i = 0 ; i < n ; i++ )
        h = h * 33 + (unsigned char)s[i];
    return h % HASH_SIZE;
}
//根据dict构建hash表
static void build_table(void)
{
    memset(table, 0, sizeof(table));

    for (int id = 0 ; id < VOCAB_SIZE ; id++ ) {
        const char *s = vocab_dict[id];
        int len = (int)strlen(s);
        unsigned int h = hash_str(s, len);

        while (table[h].key != NULL) {
                h = (h+1)%HASH_SIZE;
        }

        table[h].key = s;
        table[h].len = len;
        table[h].id = id;
    }
}


//查表，找到返回id，找不到返回-1
static int find_id ( const char *s , int len ) {
    unsigned int h = hash_str(s , len);
    while (table[h].key != NULL) {
        if (table[h].len == len && memcmp(table[h].key, s, len) == 0)//长度不等直接跳过
            return table[h].id;
        h = (h+1) % HASH_SIZE;
    }
    return -1;
}


//返回字节数
static int utf8_decode(const unsigned char *s, int n, uint32_t *cp)
{
    if (n <= 0) return 0;
    unsigned char c = s[0];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    if ((c & 0xE0) == 0xC0 && n >= 2) {
        *cp = ((c & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && n >= 3) {
        *cp = ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && n >= 4) {
        *cp = ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) |
              ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
    return 0;
}



static int is_hanzi(uint32_t cp)
{
    return ( cp >= 0x4E00 && cp <= 0x9FFF ) || ( cp >= 0x3400 && cp <= 0x4DBF ) || ( cp >= 0xF900 && cp <= 0xFAFF ) ;
}

/*
0x3002。句号
0xFF0C，逗号
0xFF01！感叹号
0xFF1F？问号
0xFF1A：冒号
0xFF1B；分号
0x3001、顿号
0xFF08（左圆括号
0xFF09）右圆括号
0x300A《左书名号
0x300B》右书名号
0x201C“左双引号
0x201D”右双引号
0x2018‘左单引号
0x2019’右单引号
0x2014—破折号
0x2026…省略号
*/
static int is_punct(uint32_t cp)
{
    switch (cp) {
    case 0x3002: case 0xFF0C: case 0xFF01: case 0xFF1F:
    case 0xFF1A: case 0xFF1B: case 0x3001: case 0xFF08:
    case 0xFF09: case 0x300A: case 0x300B: case 0x201C:
    case 0x201D: case 0x2018: case 0x2019: case 0x2014:
    case 0x2026:
        return 1;
    default:
        return 0;
    }
}


//判断整个文件是否都是合法utf-8（ai写）
static int valid_utf8( const unsigned char*s, long n )
{
    for ( long i = 0; i < n; ) {
        uint32_t cp;
        int len = utf8_decode(s + i, (int)(n - i), &cp);
        if (len <= 0) return 0;
        i += len;
    }
    return 1;
}


//以下由ai完成
#ifdef _WIN32
// Windows下把GBK转成UTF-8；失败返回 NULL
static unsigned char *gbk_to_utf8(const unsigned char *src, long n, long *out_n)
{
    int wlen = MultiByteToWideChar(936, 0, (LPCCH)src, (int)n, NULL, 0);
    if (wlen <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!w) return NULL;
    MultiByteToWideChar(936, 0, (LPCCH)src, (int)n, w, wlen);
    int ulen = WideCharToMultiByte(CP_UTF8, 0, w, wlen, NULL, 0, NULL, NULL);
    if (ulen <= 0) {
        free(w);
        return NULL;
    }
    unsigned char *u = (unsigned char *)malloc((size_t)ulen + 1);
    if (!u) {
        free(w);
        return NULL;
    }
    WideCharToMultiByte(CP_UTF8, 0, w, wlen, (LPSTR)u, ulen, NULL, NULL);
    free(w);
    u[ulen] = '\0';
    *out_n = ulen;
    return u;
}
#endif



int main(void)
{
    const char *input_path  = "./finetune_data/raw/input.txt";
    const char *out_prefix  = "./finetune_data/clean/clean";

    FILE *in = fopen(input_path, "rb");
    if (!in) {
        perror("fopen input file");//perror打印系统错误原因
        return 1;
    }

    fseek(in, 0, SEEK_END);//文件指针移动到文件末尾，用来获取文件大小。
    long size = ftell(in);//返回当前指针距离文件开头的字节偏移量
    fseek(in, 0, SEEK_SET);//文件指针挪回文件开头
    if (size < 0) {
        fprintf(stderr, "文件字节数读取失败\n");
        fclose(in);
        return 1;
    }

    unsigned char *buf = (unsigned char *)malloc((size_t)size + 1);
    if (!buf) {
        fprintf(stderr, "内存分配失败\n");
        fclose(in);
        return 1;
    }
    if (fread(buf, 1, (size_t)size, in) != (size_t)size) {
        fprintf(stderr, "fread failed\n");
        free(buf);
        fclose(in);
        return 1;
    }
    fclose(in);
    buf[size] = '\0';//缓冲区末尾手动放字符串结束符

    if (!valid_utf8(buf, size)) {//ai完成：调用外部函数校验整块内容是不是合法utf‑8
    #ifdef _WIN32
        long new_size = 0;
        unsigned char *u = gbk_to_utf8(buf, size, &new_size);
        if (!u) {
            fprintf(stderr, "GBK -> UTF-8 failed\n");
            free(buf);
            return 1;
        }
        free(buf);
        buf = u;
        size = new_size;
        printf("检测到 GBK，已转成 UTF-8\n");
    #else
        fprintf(stderr, "input is not valid UTF-8; convert it to UTF-8 first\n");
        free(buf);
        return 1;
    #endif
    }

    char txt_path[1024], bin_path[1024];
    snprintf(txt_path, sizeof(txt_path), "%s.txt", out_prefix);//拼接文本输出路径
    snprintf(bin_path, sizeof(bin_path), "%s.bin", out_prefix);

    FILE *fid_txt = fopen("./finetune_data/clean/ids.txt", "wb");
    FILE *ftxt = fopen(txt_path, "wb");
    FILE *fbin = fopen(bin_path, "wb");
    if (!ftxt||!fbin) {
        perror("fopen output");
        free(buf);
        if (ftxt) fclose(ftxt);
        if (fbin) fclose(fbin);
        return 1;
    }

    build_table();//构建词表哈希查找表

    long start = 0;
    if (size >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF)
        start = 3;

    long han = 0;
    long punct = 0;
    long tokens = 0;
    long unk = 0;

    for  ( long i = start; i < size; ) {//i的增量转移到循环内部
        uint32_t cp = 0;
        int len = utf8_decode(buf + i, (int)(size - i), &cp);
        if (len <= 0) {
            i++;
            continue;
        }

        if (is_hanzi(cp)||is_punct(cp)) {//跳过UTF‑8 BOM
            fwrite(buf + i, 1, (size_t)len, ftxt);

            int id = find_id((const char *)(buf + i), len);
            if (id < 0) {//unk id
                id = 3;
                unk++;
            }
            uint16_t t = (uint16_t)id;
            fwrite(&t, 2, 1, fbin);
            fprintf(fid_txt, "%d ", id);

            if (is_hanzi(cp))
                han++;
            else
                punct++;

            tokens++;
        }
        i += len;
    }



    printf("汉字: %ld\n", han);
    printf("标点: %ld\n", punct);
    printf("token: %ld\n", tokens);
    printf("未登录: %ld\n", unk);

    fclose(ftxt);
    fclose(fbin);
    free(buf);

    getchar();
    return 0;
}

