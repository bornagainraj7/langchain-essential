import time


def print_separator(len: int = 50):
    print("=" * len)
    print()

def print_timestamp():
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]")

def print_title(title: str):
    print_separator()
    print(f"{title}")
    print_separator()

def execution_time(start_time: float, end_time: float = time.time()):
    elapsed_time = end_time - start_time
    print(f"\nExecution time: {elapsed_time:.2f} seconds\n")
