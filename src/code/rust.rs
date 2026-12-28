//! Mẫu mã Rust cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"fn main() {
    println!("Hello, World!");
}"#
        }
        Task::Fibonacci => {
            r#"fn main() {
    let n = 10;
    let mut a = 0u64;
    let mut b = 1u64;
    for _ in 0..n {
        print!("{} ", a);
        let next = a + b;
        a = b;
        b = next;
    }
    println!();
}"#
        }
        Task::Factorial => {
            r#"fn giai_thua(n: u64) -> u64 {
    (1..=n).product()
}

fn main() {
    let n = 10;
    println!("{}! = {}", n, giai_thua(n));
}"#
        }
        Task::Prime => {
            r#"fn la_nguyen_to(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut i = 2;
    while i * i <= n {
        if n % i == 0 {
            return false;
        }
        i += 1;
    }
    true
}

fn main() {
    for n in 1..=30 {
        if la_nguyen_to(n) {
            print!("{} ", n);
        }
    }
    println!();
}"#
        }
        Task::Reverse => {
            r#"fn main() {
    let s = "xin chào";
    let dao: String = s.chars().rev().collect();
    println!("{}", dao);
}"#
        }
        Task::Sort => {
            r#"fn sap_xep_noi_bot(a: &mut [i32]) {
    let n = a.len();
    if n < 2 {
        return;
    }
    for i in 0..n {
        for j in 0..n - 1 - i {
            if a[j] > a[j + 1] {
                a.swap(j, j + 1);
            }
        }
    }
}

fn main() {
    let mut a = [5, 2, 9, 1, 5, 6];
    sap_xep_noi_bot(&mut a);
    println!("{:?}", a);
}"#
        }
        Task::Max => {
            r#"fn lon_nhat(a: &[i32]) -> Option<i32> {
    a.iter().copied().max()
}

fn main() {
    let a = [5, 2, 9, 1, 5, 6];
    match lon_nhat(&a) {
        Some(m) => println!("Giá trị lớn nhất: {}", m),
        None => println!("Mảng rỗng"),
    }
}"#
        }
        Task::FizzBuzz => {
            r#"fn main() {
    for i in 1..=100 {
        if i % 15 == 0 {
            println!("FizzBuzz");
        } else if i % 3 == 0 {
            println!("Fizz");
        } else if i % 5 == 0 {
            println!("Buzz");
        } else {
            println!("{}", i);
        }
    }
}"#
        }
        Task::Gcd => {
            r#"fn ucln(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn main() {
    println!("{}", ucln(48, 18)); // 6
}"#
        }
        Task::LeapYear => {
            r#"fn la_nam_nhuan(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn main() {
    for y in [1900, 2000, 2024, 2025] {
        let nhan = if la_nam_nhuan(y) { "nhuận" } else { "không nhuận" };
        println!("{}: {}", y, nhan);
    }
}"#
        }
        Task::BinarySearch => {
            r#"fn tim_nhi_phan(a: &[i32], x: i32) -> Option<usize> {
    let mut lo = 0isize;
    let mut hi = a.len() as isize - 1;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let v = a[mid as usize];
        if v == x {
            return Some(mid as usize);
        } else if v < x {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    None
}

fn main() {
    let a = [1, 3, 5, 7, 9, 11];
    println!("{:?}", tim_nhi_phan(&a, 7)); // Some(3)
    println!("{:?}", tim_nhi_phan(&a, 4)); // None
}"#
        }
    }
}
