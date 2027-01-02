# -*- coding: utf-8 -*-
# day41_课51_读一次库多问.py —— 课51：把“读库”挪到函数外面，读一次、问三句
# 和课50 的差别：课50 里 读库() 长在函数肚子里，问三句就读三次盘；这一课把它挪到 main，
# 读一次就够，函数只收已经读好的索引与清单。第三问照旧演“资料里没有就直说没有”。
# 2027/01/01 12:17   #记录最后修改时间
import json                                       # 清单是 json 文字，要转回清单
import os                                         # 拼出脚本同目录下的文件路径
import shutil                                     # 把索引复制成英文名（faiss 读不了中文路径）
import tempfile                                   # 拿系统临时目录，整条路径全英文
import urllib.request                             # 发给本机 Ollama，把文字变数字、把清单变回答
import faiss                                      # 索引库：读盘、按问题搜最近的几条
import numpy                                      # 数字表格，索引只吃这种

OLLAMA = "http://127.0.0.1:11434"                                     # 本机 Ollama 的地址
EMBED_MODEL = "bge-m3:latest"                                         # 变数字的模型，要和建库时同一个
CHAT_MODEL = "qwen2.5:3b"                                             # 写回答的模型
HERE = os.path.dirname(os.path.abspath(__file__))                      # 脚本自己所在的文件夹
索引路径 = os.path.join(HERE, "资料_课47_索引.faiss")                   # 课47 存好的索引（中文名）
清单路径 = os.path.join(HERE, "资料_课47_条们.json")                    # 和索引成对的那份清单
临时索引 = os.path.join(tempfile.gettempdir(), "k51_index.faiss")      # 英文中转路径


def 读库():                                        # 只干一件事：把索引和清单一起读回来
    shutil.copy2(索引路径, 临时索引)                  # 先复制成英文名，faiss 才打得开中文名那份
    索引 = faiss.read_index(临时索引)                 # 把索引读进来，条数和宽度都在文件里
    with open(清单路径, encoding="utf-8") as f:       # 打开与索引成对的那份清单
        条们 = json.loads(f.read())                   # 文字转清单，7 条
    return 索引, 条们                                 # 交出两样：索引、清单


def embed(text):                                    # 把一段文字变成一组 1024 个数
    payload = {"model": EMBED_MODEL, "input": text}                        # 请求体：模型名＋要变的文字
    req = urllib.request.Request(                                          # 组一个 POST 请求
        OLLAMA + "/api/embed",                                             # 打到变数字的接口
        data=json.dumps(payload).encode("utf-8"),                          # 字典转文字、文字转字节
        headers={"Content-Type": "application/json"},                       # 告诉服务端进来的是 JSON
        method="POST",                                                      # 用 POST 送过去
    )                                                                       # 请求组好
    with urllib.request.urlopen(req, timeout=60) as resp:                   # 真发出去，最多等 60 秒
        data = json.loads(resp.read().decode("utf-8"))                      # 字节转文字、文字转字典
    return data["embeddings"][0]                     # 取那一组数交给调用它的地方


def ask(messages):                                  # 把两条清单交给模型，拿回它写的那句话
    payload = {"model": CHAT_MODEL, "messages": messages, "stream": False}   # 模型名＋清单＋不要流式
    req = urllib.request.Request(                                           # 组一个 POST 请求
        OLLAMA + "/api/chat",                                               # 打到对话接口
        data=json.dumps(payload).encode("utf-8"),                            # 字典转文字、文字转字节
        headers={"Content-Type": "application/json"},                         # 进来的是 JSON
        method="POST",                                                        # 用 POST 送过去
    )                                                                         # 请求组好
    with urllib.request.urlopen(req, timeout=120) as resp:                     # 模型慢，给足 120 秒
        data = json.loads(resp.read().decode("utf-8"))                         # 字节转文字、文字转字典
    return data["message"]["content"]                # 只取模型写的那句话


def 问一句(索引, 条们, 问题, 要几条):                  # 这一课的主角：进来四样，出去两样
    问题向量 = numpy.array([embed(问题)], dtype="float32")     # 问题变 1024 个数，装成一行表格
    faiss.normalize_L2(问题向量)                      # 拉成单位长度，分数才好比大小
    分数们, 编号们 = 索引.search(问题向量, 要几条)      # 库交回两样：分数表、编号表
    前几条 = []                                      # 空清单装“分数＋原文”，一会儿一起交出去
    for 序 in range(要几条):                          # 要几条就转几圈
        位置 = int(编号们[0][序])                      # 这一条的编号（从 0 数）
        前几条.append([round(float(分数们[0][序]), 3), 条们[位置]])   # 分数留三位，原文用同一个编号去清单取
    资料 = ""                                        # 空口袋装拼好的资料
    for 序 in range(len(前几条)):                      # 一条一条过
        资料 = 资料 + "%d. %s" % (序 + 1, 前几条[序][1]) + "\n"    # 接上“序号. 原文”，再跟一个换行
    messages = [                                      # 递给模型的两条清单
        {"role": "system", "content": "只根据下面资料回答；资料里没有就说「资料里没有」，不要编。"},   # 第一项：规矩
        {"role": "user", "content": "资料：\n%s\n\n问题：%s" % (资料, 问题)},                        # 第二项：资料＋问题
    ]                                                 # 清单到此结束，两项齐了
    答案 = ask(messages)                              # 调模型，拿回它写的话
    return 答案, 前几条                                # 交出两样：答案、前几条（分数＋原文）

# 脚本从这里开始，读一次库，再连问三句，三问共用一份索引与清单，每问之间空一行。
def main():                                         # 脚本从这里开始：读一次库，再连问三句
    索引, 条们 = 读库()                              # 只在这里读一次；三问共用这一份
    print("库读好了：", len(条们), "条")               # 屏上留证据：库读进来几条
    问题们 = [                                          # 准备四个问题
        "老友粉有货吗？外卖起送多少？",                 # 第一问：同一句里两个问题
        "几点开门？",                                   # 第二问：只问时间
        "能用微信付款吗？",                             # 第三问：问付款方式
        "螺蛳粉多少钱？",                               # 第四问：问价格
    ]                                                   # 问题清单到此结束，四问齐了
    for 问题 in 问题们:                               # 四个问题各走一遍同一个函数
        答案, 前几条 = 问一句(索引, 条们, 问题, 3)     # 调用：进来四样，出去答案与前几条
        print("问句：", 问题)                           # 屏上标清是哪个问题
        print("答案：", 答案)                           # 屏上给证据：模型写的那句话

        for 序 in range(len(前几条)):                  # 前几条也印出来
            分数, 原文 = 前几条[序]                     # 一条拆成两样：分数、原文
            print("   ", 序 + 1, "｜", 分数, "｜", 原文[:30])   # 序号、分数、原文前 30 字
        print()                                      # 每组之间空一行，屏上好分


if __name__ == "__main__":                          # 右键运行时从这里开始
    main()                                          # 走整趟：读一次库、四问四答
