//! Mẫu mã C++ cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"#include <iostream>
using namespace std;

int main() {
    cout << "Hello, World!" << endl;
    return 0;
}"#
        }
        Task::Fibonacci => {
            r#"#include <iostream>
using namespace std;

int main() {
    int n = 10;
    long long a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        cout << a << " ";
        long long next = a + b;
        a = b;
        b = next;
    }
    cout << endl;
    return 0;
}"#
        }
        Task::Factorial => {
            r#"#include <iostream>
using namespace std;

long long giaiThua(int n) {
    long long kq = 1;
    for (int i = 2; i <= n; i++) kq *= i;
    return kq;
}

int main() {
    cout << giaiThua(10) << endl; // 3628800
    return 0;
}"#
        }
        Task::Prime => {
            r#"#include <iostream>
using namespace std;

bool laNguyenTo(int n) {
    if (n < 2) return false;
    for (int i = 2; 1LL * i * i <= n; i++) {
        if (n % i == 0) return false;
    }
    return true;
}

int main() {
    for (int n = 1; n <= 30; n++) {
        if (laNguyenTo(n)) cout << n << " ";
    }
    cout << endl;
    return 0;
}"#
        }
        Task::Reverse => {
            r#"#include <algorithm>
#include <iostream>
#include <string>
using namespace std;

int main() {
    // Đảo theo byte: dùng chuỗi ASCII; tiếng Việt UTF-8 cần xử lý riêng.
    string s = "hello";
    reverse(s.begin(), s.end());
    cout << s << endl;
    return 0;
}"#
        }
        Task::Sort => {
            r#"#include <iostream>
#include <utility>
#include <vector>
using namespace std;

void sapXepNoiBot(vector<int>& a) {
    int n = (int)a.size();
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n - 1 - i; j++) {
            if (a[j] > a[j + 1]) swap(a[j], a[j + 1]);
        }
    }
}

int main() {
    vector<int> a = {5, 2, 9, 1, 5, 6};
    sapXepNoiBot(a);
    for (int x : a) cout << x << " ";
    cout << endl;
    return 0;
}"#
        }
        Task::Max => {
            r#"#include <algorithm>
#include <iostream>
#include <vector>
using namespace std;

int main() {
    vector<int> a = {5, 2, 9, 1, 5, 6};
    if (a.empty()) {
        cout << "Mang rong" << endl;
        return 0;
    }
    cout << *max_element(a.begin(), a.end()) << endl;
    return 0;
}"#
        }
        Task::FizzBuzz => {
            r#"#include <iostream>
using namespace std;

int main() {
    for (int i = 1; i <= 100; i++) {
        if (i % 15 == 0) cout << "FizzBuzz\n";
        else if (i % 3 == 0) cout << "Fizz\n";
        else if (i % 5 == 0) cout << "Buzz\n";
        else cout << i << "\n";
    }
    return 0;
}"#
        }
        Task::Gcd => {
            r#"#include <iostream>
using namespace std;

long long ucln(long long a, long long b) {
    while (b != 0) {
        long long r = a % b;
        a = b;
        b = r;
    }
    return a;
}

int main() {
    cout << ucln(48, 18) << endl; // 6
    return 0;
}"#
        }
        Task::LeapYear => {
            r#"#include <iostream>
using namespace std;

bool laNamNhuan(int y) {
    return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
}

int main() {
    int ds[] = {1900, 2000, 2024, 2025};
    for (int y : ds) {
        cout << y << ": " << (laNamNhuan(y) ? "nhuan" : "khong nhuan") << "\n";
    }
    return 0;
}"#
        }
        Task::BinarySearch => {
            r#"#include <iostream>
#include <vector>
using namespace std;

int timNhiPhan(const vector<int>& a, int x) {
    int lo = 0, hi = (int)a.size() - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] == x) return mid;
        if (a[mid] < x) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int main() {
    vector<int> a = {1, 3, 5, 7, 9, 11};
    cout << timNhiPhan(a, 7) << endl; // 3
    cout << timNhiPhan(a, 4) << endl; // -1
    return 0;
}"#
        }
    }
}
