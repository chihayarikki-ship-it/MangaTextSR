"""跨 IO、容器与推理层共享的取消信号。"""


class JobCancelled(Exception):
    """任务在原子发布之前取消；已完成缓存可以保留。"""
