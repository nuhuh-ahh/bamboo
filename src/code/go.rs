//! Mẫu mã Go cho từng bài toán trong kỹ năng lập trình.

use super::Task;

pub fn snippet(task: Task) -> &'static str {
    match task {
        Task::Hello => {
            r#"package main

import "fmt"

func main() {
	fmt.Println("Hello, World!")
}"#
        }
        Task::Fibonacci => {
            r#"package main

import "fmt"

func main() {
	n := 10
	a, b := 0, 1
	for i := 0; i < n; i++ {
		fmt.Print(a, " ")
		a, b = b, a+b
	}
	fmt.Println()
}"#
        }
        Task::Factorial => {
            r#"package main

import "fmt"

func giaiThua(n int) int {
	kq := 1
	for i := 2; i <= n; i++ {
		kq *= i
	}
	return kq
}

func main() {
	fmt.Println(giaiThua(10)) // 3628800
}"#
        }
        Task::Prime => {
            r#"package main

import "fmt"

func laNguyenTo(n int) bool {
	if n < 2 {
		return false
	}
	for i := 2; i*i <= n; i++ {
		if n%i == 0 {
			return false
		}
	}
	return true
}

func main() {
	for n := 1; n <= 30; n++ {
		if laNguyenTo(n) {
			fmt.Print(n, " ")
		}
	}
	fmt.Println()
}"#
        }
        Task::Reverse => {
            r#"package main

import "fmt"

func main() {
	s := []rune("xin chào")
	for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {
		s[i], s[j] = s[j], s[i]
	}
	fmt.Println(string(s))
}"#
        }
        Task::Sort => {
            r#"package main

import "fmt"

func sapXepNoiBot(a []int) {
	for i := 0; i < len(a); i++ {
		for j := 0; j < len(a)-1-i; j++ {
			if a[j] > a[j+1] {
				a[j], a[j+1] = a[j+1], a[j]
			}
		}
	}
}

func main() {
	a := []int{5, 2, 9, 1, 5, 6}
	sapXepNoiBot(a)
	fmt.Println(a)
}"#
        }
        Task::Max => {
            r#"package main

import "fmt"

func main() {
	a := []int{5, 2, 9, 1, 5, 6}
	if len(a) == 0 {
		fmt.Println("Mảng rỗng")
		return
	}
	max := a[0]
	for _, x := range a[1:] {
		if x > max {
			max = x
		}
	}
	fmt.Println(max)
}"#
        }
        Task::FizzBuzz => {
            r#"package main

import "fmt"

func main() {
	for i := 1; i <= 100; i++ {
		switch {
		case i%15 == 0:
			fmt.Println("FizzBuzz")
		case i%3 == 0:
			fmt.Println("Fizz")
		case i%5 == 0:
			fmt.Println("Buzz")
		default:
			fmt.Println(i)
		}
	}
}"#
        }
        Task::Gcd => {
            r#"package main

import "fmt"

func ucln(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func main() {
	fmt.Println(ucln(48, 18)) // 6
}"#
        }
        Task::LeapYear => {
            r#"package main

import "fmt"

func laNamNhuan(y int) bool {
	return (y%4 == 0 && y%100 != 0) || y%400 == 0
}

func main() {
	for _, y := range []int{1900, 2000, 2024, 2025} {
		fmt.Println(y, laNamNhuan(y))
	}
}"#
        }
        Task::BinarySearch => {
            r#"package main

import "fmt"

func timNhiPhan(a []int, x int) int {
	lo, hi := 0, len(a)-1
	for lo <= hi {
		mid := lo + (hi-lo)/2
		if a[mid] == x {
			return mid
		}
		if a[mid] < x {
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	return -1
}

func main() {
	a := []int{1, 3, 5, 7, 9, 11}
	fmt.Println(timNhiPhan(a, 7)) // 3
	fmt.Println(timNhiPhan(a, 4)) // -1
}"#
        }
    }
}
