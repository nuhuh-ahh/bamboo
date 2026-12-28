//! Mẫu mã JavaScript cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"console.log("Hello, World!");"#
        }
        Task::Fibonacci => {
            r#"const n = 10;
const day = [];
let a = 0, b = 1;
for (let i = 0; i < n; i++) {
  day.push(a);
  [a, b] = [b, a + b];
}
console.log(day.join(" "));"#
        }
        Task::Factorial => {
            r#"function giaiThua(n) {
  let ketQua = 1;
  for (let i = 2; i <= n; i++) ketQua *= i;
  return ketQua;
}
console.log(giaiThua(10)); // 3628800"#
        }
        Task::Prime => {
            r#"function laNguyenTo(n) {
  if (n < 2) return false;
  for (let i = 2; i * i <= n; i++) {
    if (n % i === 0) return false;
  }
  return true;
}
const ds = [];
for (let n = 1; n <= 30; n++) {
  if (laNguyenTo(n)) ds.push(n);
}
console.log(ds.join(" "));"#
        }
        Task::Reverse => {
            r#"const s = "xin chào";
console.log([...s].reverse().join(""));"#
        }
        Task::Sort => {
            r#"function sapXepNoiBot(a) {
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < a.length - 1 - i; j++) {
      if (a[j] > a[j + 1]) {
        const tam = a[j];
        a[j] = a[j + 1];
        a[j + 1] = tam;
      }
    }
  }
  return a;
}
console.log(sapXepNoiBot([5, 2, 9, 1, 5, 6]));"#
        }
        Task::Max => {
            r#"const a = [5, 2, 9, 1, 5, 6];
console.log(a.length ? Math.max(...a) : "Mảng rỗng");"#
        }
        Task::FizzBuzz => {
            r#"for (let i = 1; i <= 100; i++) {
  if (i % 15 === 0) console.log("FizzBuzz");
  else if (i % 3 === 0) console.log("Fizz");
  else if (i % 5 === 0) console.log("Buzz");
  else console.log(i);
}"#
        }
        Task::Gcd => {
            r#"function ucln(a, b) {
  while (b !== 0) {
    const r = a % b;
    a = b;
    b = r;
  }
  return a;
}
console.log(ucln(48, 18)); // 6"#
        }
        Task::LeapYear => {
            r#"function laNamNhuan(y) {
  return (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
}
for (const y of [1900, 2000, 2024, 2025]) {
  console.log(y, laNamNhuan(y));
}"#
        }
        Task::BinarySearch => {
            r#"function timNhiPhan(a, x) {
  let lo = 0, hi = a.length - 1;
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (a[mid] === x) return mid;
    if (a[mid] < x) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}
console.log(timNhiPhan([1, 3, 5, 7, 9, 11], 7)); // 3
console.log(timNhiPhan([1, 3, 5, 7, 9, 11], 4)); // -1"#
        }
    }
}
