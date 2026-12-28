//! Mẫu mã Python cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"print("Hello, World!")"#
        }
        Task::Fibonacci => {
            r#"n = 10
a, b = 0, 1
for _ in range(n):
    print(a, end=" ")
    a, b = b, a + b
print()"#
        }
        Task::Factorial => {
            r#"def giai_thua(n):
    ket_qua = 1
    for i in range(2, n + 1):
        ket_qua *= i
    return ket_qua


print(giai_thua(10))  # 3628800"#
        }
        Task::Prime => {
            r#"def la_nguyen_to(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


print([n for n in range(1, 31) if la_nguyen_to(n)])"#
        }
        Task::Reverse => {
            r#"s = "xin chào"
print(s[::-1])"#
        }
        Task::Sort => {
            r#"def sap_xep_noi_bot(a):
    n = len(a)
    for i in range(n):
        for j in range(n - 1 - i):
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
    return a


print(sap_xep_noi_bot([5, 2, 9, 1, 5, 6]))"#
        }
        Task::Max => {
            r#"a = [5, 2, 9, 1, 5, 6]
print(max(a) if a else "Mảng rỗng")"#
        }
        Task::FizzBuzz => {
            r#"for i in range(1, 101):
    if i % 15 == 0:
        print("FizzBuzz")
    elif i % 3 == 0:
        print("Fizz")
    elif i % 5 == 0:
        print("Buzz")
    else:
        print(i)"#
        }
        Task::Gcd => {
            r#"def ucln(a, b):
    while b:
        a, b = b, a % b
    return a


print(ucln(48, 18))  # 6"#
        }
        Task::LeapYear => {
            r#"def la_nam_nhuan(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


for y in (1900, 2000, 2024, 2025):
    print(y, la_nam_nhuan(y))"#
        }
        Task::BinarySearch => {
            r#"def tim_nhi_phan(a, x):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == x:
            return mid
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


print(tim_nhi_phan([1, 3, 5, 7, 9, 11], 7))  # 3
print(tim_nhi_phan([1, 3, 5, 7, 9, 11], 4))  # -1"#
        }
    }
}
