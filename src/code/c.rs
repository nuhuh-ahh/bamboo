//! Mẫu mã C cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"#include <stdio.h>

int main(void) {
    printf("Hello, World!\n");
    return 0;
}"#
        }
        Task::Fibonacci => {
            r#"#include <stdio.h>

int main(void) {
    int n = 10;
    unsigned long long a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        printf("%llu ", a);
        unsigned long long next = a + b;
        a = b;
        b = next;
    }
    printf("\n");
    return 0;
}"#
        }
        Task::Factorial => {
            r#"#include <stdio.h>

unsigned long long giai_thua(int n) {
    unsigned long long kq = 1;
    for (int i = 2; i <= n; i++) kq *= i;
    return kq;
}

int main(void) {
    printf("%llu\n", giai_thua(10)); /* 3628800 */
    return 0;
}"#
        }
        Task::Prime => {
            r#"#include <stdbool.h>
#include <stdio.h>

bool la_nguyen_to(int n) {
    if (n < 2) return false;
    for (int i = 2; 1LL * i * i <= n; i++) {
        if (n % i == 0) return false;
    }
    return true;
}

int main(void) {
    for (int n = 1; n <= 30; n++) {
        if (la_nguyen_to(n)) printf("%d ", n);
    }
    printf("\n");
    return 0;
}"#
        }
        Task::Reverse => {
            r#"#include <stdio.h>
#include <string.h>

int main(void) {
    /* Đảo theo byte: dùng chuỗi ASCII; tiếng Việt UTF-8 cần xử lý riêng. */
    char s[] = "hello";
    int n = (int)strlen(s);
    for (int i = 0; i < n / 2; i++) {
        char tam = s[i];
        s[i] = s[n - 1 - i];
        s[n - 1 - i] = tam;
    }
    printf("%s\n", s); /* olleh */
    return 0;
}"#
        }
        Task::Sort => {
            r#"#include <stdio.h>

void sap_xep_noi_bot(int a[], int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n - 1 - i; j++) {
            if (a[j] > a[j + 1]) {
                int tam = a[j];
                a[j] = a[j + 1];
                a[j + 1] = tam;
            }
        }
    }
}

int main(void) {
    int a[] = {5, 2, 9, 1, 5, 6};
    int n = (int)(sizeof(a) / sizeof(a[0]));
    sap_xep_noi_bot(a, n);
    for (int i = 0; i < n; i++) printf("%d ", a[i]);
    printf("\n");
    return 0;
}"#
        }
        Task::Max => {
            r#"#include <stdio.h>

int main(void) {
    int a[] = {5, 2, 9, 1, 5, 6};
    int n = (int)(sizeof(a) / sizeof(a[0]));
    int max = a[0];
    for (int i = 1; i < n; i++) {
        if (a[i] > max) max = a[i];
    }
    printf("%d\n", max); /* 9 */
    return 0;
}"#
        }
        Task::FizzBuzz => {
            r#"#include <stdio.h>

int main(void) {
    for (int i = 1; i <= 100; i++) {
        if (i % 15 == 0) puts("FizzBuzz");
        else if (i % 3 == 0) puts("Fizz");
        else if (i % 5 == 0) puts("Buzz");
        else printf("%d\n", i);
    }
    return 0;
}"#
        }
        Task::Gcd => {
            r#"#include <stdio.h>

long long ucln(long long a, long long b) {
    while (b != 0) {
        long long r = a % b;
        a = b;
        b = r;
    }
    return a;
}

int main(void) {
    printf("%lld\n", ucln(48, 18)); /* 6 */
    return 0;
}"#
        }
        Task::LeapYear => {
            r#"#include <stdbool.h>
#include <stdio.h>

bool la_nam_nhuan(int y) {
    return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
}

int main(void) {
    int ds[] = {1900, 2000, 2024, 2025};
    for (int i = 0; i < 4; i++) {
        printf("%d: %s\n", ds[i], la_nam_nhuan(ds[i]) ? "nhuan" : "khong nhuan");
    }
    return 0;
}"#
        }
        Task::BinarySearch => {
            r#"#include <stdio.h>

int tim_nhi_phan(const int a[], int n, int x) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] == x) return mid;
        if (a[mid] < x) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int main(void) {
    int a[] = {1, 3, 5, 7, 9, 11};
    int n = (int)(sizeof(a) / sizeof(a[0]));
    printf("%d\n", tim_nhi_phan(a, n, 7)); /* 3 */
    printf("%d\n", tim_nhi_phan(a, n, 4)); /* -1 */
    return 0;
}"#
        }
    }
}
