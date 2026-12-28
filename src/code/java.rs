//! Mẫu mã Java cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"public class Main {
    public static void main(String[] args) {
        System.out.println("Hello, World!");
    }
}"#
        }
        Task::Fibonacci => {
            r#"public class Main {
    public static void main(String[] args) {
        int n = 10;
        long a = 0, b = 1;
        for (int i = 0; i < n; i++) {
            System.out.print(a + " ");
            long next = a + b;
            a = b;
            b = next;
        }
        System.out.println();
    }
}"#
        }
        Task::Factorial => {
            r#"public class Main {
    static long giaiThua(int n) {
        long kq = 1;
        for (int i = 2; i <= n; i++) kq *= i;
        return kq;
    }

    public static void main(String[] args) {
        System.out.println(giaiThua(10)); // 3628800
    }
}"#
        }
        Task::Prime => {
            r#"public class Main {
    static boolean laNguyenTo(int n) {
        if (n < 2) return false;
        for (int i = 2; 1L * i * i <= n; i++) {
            if (n % i == 0) return false;
        }
        return true;
    }

    public static void main(String[] args) {
        for (int n = 1; n <= 30; n++) {
            if (laNguyenTo(n)) System.out.print(n + " ");
        }
        System.out.println();
    }
}"#
        }
        Task::Reverse => {
            r#"public class Main {
    public static void main(String[] args) {
        String s = "xin chào";
        String dao = new StringBuilder(s).reverse().toString();
        System.out.println(dao);
    }
}"#
        }
        Task::Sort => {
            r#"import java.util.Arrays;

public class Main {
    static void sapXepNoiBot(int[] a) {
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < a.length - 1 - i; j++) {
                if (a[j] > a[j + 1]) {
                    int tam = a[j];
                    a[j] = a[j + 1];
                    a[j + 1] = tam;
                }
            }
        }
    }

    public static void main(String[] args) {
        int[] a = {5, 2, 9, 1, 5, 6};
        sapXepNoiBot(a);
        System.out.println(Arrays.toString(a));
    }
}"#
        }
        Task::Max => {
            r#"public class Main {
    public static void main(String[] args) {
        int[] a = {5, 2, 9, 1, 5, 6};
        if (a.length == 0) {
            System.out.println("Mảng rỗng");
            return;
        }
        int max = a[0];
        for (int x : a) {
            if (x > max) max = x;
        }
        System.out.println(max);
    }
}"#
        }
        Task::FizzBuzz => {
            r#"public class Main {
    public static void main(String[] args) {
        for (int i = 1; i <= 100; i++) {
            if (i % 15 == 0) System.out.println("FizzBuzz");
            else if (i % 3 == 0) System.out.println("Fizz");
            else if (i % 5 == 0) System.out.println("Buzz");
            else System.out.println(i);
        }
    }
}"#
        }
        Task::Gcd => {
            r#"public class Main {
    static long ucln(long a, long b) {
        while (b != 0) {
            long r = a % b;
            a = b;
            b = r;
        }
        return a;
    }

    public static void main(String[] args) {
        System.out.println(ucln(48, 18)); // 6
    }
}"#
        }
        Task::LeapYear => {
            r#"public class Main {
    static boolean laNamNhuan(int y) {
        return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    }

    public static void main(String[] args) {
        int[] ds = {1900, 2000, 2024, 2025};
        for (int y : ds) {
            System.out.println(y + ": " + (laNamNhuan(y) ? "nhuận" : "không nhuận"));
        }
    }
}"#
        }
        Task::BinarySearch => {
            r#"public class Main {
    static int timNhiPhan(int[] a, int x) {
        int lo = 0, hi = a.length - 1;
        while (lo <= hi) {
            int mid = lo + (hi - lo) / 2;
            if (a[mid] == x) return mid;
            if (a[mid] < x) lo = mid + 1;
            else hi = mid - 1;
        }
        return -1;
    }

    public static void main(String[] args) {
        int[] a = {1, 3, 5, 7, 9, 11};
        System.out.println(timNhiPhan(a, 7)); // 3
        System.out.println(timNhiPhan(a, 4)); // -1
    }
}"#
        }
    }
}
