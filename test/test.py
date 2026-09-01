import random
import time

t1 = time.time()
unique_prefix = f"[{int(time.time() * 1000000)}_{random.randint(1000, 9999)}] "
t2 = time.time()

print(unique_prefix)
print(t2-t1)