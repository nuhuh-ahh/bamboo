//! Kỹ năng lập trình: nhận diện yêu cầu "viết code ..." và trả về mẫu mã nguồn
//! soạn sẵn cho 7 ngôn ngữ (Rust, Python, JavaScript, C++, C, Java, Go).
//!
//! Mô hình không sinh code tự do. Mỗi bài toán là một mẫu viết tay, kèm giải thích
//! ngắn và độ phức tạp; yêu cầu ngoài danh sách sẽ được nói rõ là chưa có mẫu.

mod c;
mod cpp;
mod go;
mod java;
mod javascript;
mod python;
mod rust;

use crate::lang::Lang as OutLang;
use crate::text::{fold, fold_norm};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lang {
    Rust,
    Python,
    JavaScript,
    Cpp,
    C,
    Java,
    Go,
}

impl Lang {
    pub fn name(self) -> &'static str {
        match self {
            Lang::Rust => "Rust",
            Lang::Python => "Python",
            Lang::JavaScript => "JavaScript",
            Lang::Cpp => "C++",
            Lang::C => "C",
            Lang::Java => "Java",
            Lang::Go => "Go",
        }
    }

    fn fence(self) -> &'static str {
        match self {
            Lang::Rust => "rust",
            Lang::Python => "python",
            Lang::JavaScript => "javascript",
            Lang::Cpp => "cpp",
            Lang::C => "c",
            Lang::Java => "java",
            Lang::Go => "go",
        }
    }

    pub fn all_names() -> &'static str {
        "Rust, Python, JavaScript, C++, C, Java, Go"
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Task {
    Hello,
    Fibonacci,
    Factorial,
    Prime,
    Reverse,
    Sort,
    Max,
    FizzBuzz,
    Gcd,
    LeapYear,
    BinarySearch,
}

impl Task {
    pub fn all() -> &'static [Task] {
        &[
            Task::Hello,
            Task::Fibonacci,
            Task::Factorial,
            Task::Prime,
            Task::Reverse,
            Task::Sort,
            Task::Max,
            Task::FizzBuzz,
            Task::Gcd,
            Task::LeapYear,
            Task::BinarySearch,
        ]
    }

    pub fn title(self) -> &'static str {
        match self {
            Task::Hello => "in ra dòng Hello, World!",
            Task::Fibonacci => "in n số Fibonacci đầu tiên",
            Task::Factorial => "tính giai thừa n!",
            Task::Prime => "kiểm tra số nguyên tố",
            Task::Reverse => "đảo ngược chuỗi",
            Task::Sort => "sắp xếp mảng tăng dần (nổi bọt)",
            Task::Max => "tìm giá trị lớn nhất trong mảng",
            Task::FizzBuzz => "in dãy FizzBuzz từ 1 đến 100",
            Task::Gcd => "tìm ước chung lớn nhất (ƯCLN)",
            Task::LeapYear => "kiểm tra năm nhuận",
            Task::BinarySearch => "tìm kiếm nhị phân",
        }
    }

    pub fn note(self) -> &'static str {
        match self {
            Task::Hello => "Đây là chương trình đầu tiên kinh điển: in ra màn hình dòng chữ Hello, World!.",
            Task::Fibonacci => "Dãy Fibonacci có F(0) = 0, F(1) = 1 và F(n) = F(n-1) + F(n-2). Cách lặp này tốn O(n) thời gian và O(1) bộ nhớ.",
            Task::Factorial => "n! = 1 × 2 × ... × n, quy ước 0! = 1. Cách lặp tốn O(n); với n quá lớn, số nguyên sẽ bị tràn nên cần kiểu dữ liệu lớn hoặc BigInt.",
            Task::Prime => "Số nguyên tố là số lớn hơn 1 và chỉ chia hết cho 1 và chính nó. Chỉ cần thử chia tới căn bậc hai của n nên độ phức tạp là O(√n).",
            Task::Reverse => "Đảo ngược chuỗi bằng cách duyệt từ cuối về đầu hoặc đổi chỗ các cặp ký tự đối xứng, tốn O(n). Với tiếng Việt, hãy đảo theo ký tự Unicode chứ không theo byte.",
            Task::Sort => "Sắp xếp nổi bọt (bubble sort) đổi chỗ hai phần tử kề nhau nếu ngược thứ tự, dễ hiểu nhưng tốn O(n²). Khi làm dự án thật, nên dùng hàm sắp xếp có sẵn của ngôn ngữ.",
            Task::Max => "Duyệt từng phần tử một lượt và giữ lại giá trị lớn nhất đã gặp, tốn O(n) thời gian và O(1) bộ nhớ.",
            Task::FizzBuzz => "Bài kiểm tra kinh điển khi phỏng vấn: số chia hết cho 3 in Fizz, chia hết cho 5 in Buzz, chia hết cho cả 15 in FizzBuzz, còn lại in chính số đó.",
            Task::Gcd => "Thuật toán Euclid dựa trên tính chất ƯCLN(a, b) = ƯCLN(b, a mod b), chạy trong O(log min(a, b)).",
            Task::LeapYear => "Năm nhuận là năm chia hết cho 4 nhưng không chia hết cho 100, hoặc chia hết cho 400. Ví dụ 2024 là năm nhuận, còn 1900 thì không.",
            Task::BinarySearch => "Tìm kiếm nhị phân chỉ dùng được trên mảng đã sắp xếp: mỗi bước so sánh với phần tử giữa rồi loại một nửa, tốn O(log n).",
        }
    }

    /// Tên bài toán theo ngôn ngữ trả lời.
    pub fn title_for(self, out: OutLang) -> &'static str {
        match out {
            OutLang::Vi => self.title(),
            OutLang::En => match self {
                Task::Hello => "print Hello, World!",
                Task::Fibonacci => "print the first n Fibonacci numbers",
                Task::Factorial => "compute n! (factorial)",
                Task::Prime => "check whether a number is prime",
                Task::Reverse => "reverse a string",
                Task::Sort => "sort an array in ascending order (bubble sort)",
                Task::Max => "find the largest value in an array",
                Task::FizzBuzz => "print FizzBuzz from 1 to 100",
                Task::Gcd => "find the greatest common divisor (GCD)",
                Task::LeapYear => "check whether a year is a leap year",
                Task::BinarySearch => "binary search in a sorted array",
            },
            OutLang::Zh => match self {
                Task::Hello => "输出 Hello, World!",
                Task::Fibonacci => "输出前 n 个斐波那契数",
                Task::Factorial => "计算 n 的阶乘 n!",
                Task::Prime => "判断一个数是否为素数",
                Task::Reverse => "反转字符串",
                Task::Sort => "对数组升序排序（冒泡排序）",
                Task::Max => "找出数组中的最大值",
                Task::FizzBuzz => "输出 1 到 100 的 FizzBuzz",
                Task::Gcd => "求最大公约数（GCD）",
                Task::LeapYear => "判断某一年是否为闰年",
                Task::BinarySearch => "二分查找",
            },
        }
    }

    /// Ghi chú giải thích + độ phức tạp theo ngôn ngữ trả lời.
    pub fn note_for(self, out: OutLang) -> &'static str {
        match out {
            OutLang::Vi => self.note(),
            OutLang::En => match self {
                Task::Hello => "The classic first program: print the line Hello, World! to the screen.",
                Task::Fibonacci => "Fibonacci has F(0) = 0, F(1) = 1 and F(n) = F(n-1) + F(n-2). This iterative version takes O(n) time and O(1) extra space.",
                Task::Factorial => "n! = 1 × 2 × ... × n, with 0! = 1 by convention. The loop takes O(n); for very large n the integer overflows, so use a big-integer type.",
                Task::Prime => "A prime is a number greater than 1 divisible only by 1 and itself. Testing divisors up to the square root gives O(√n) time.",
                Task::Reverse => "Reverse a string by walking from the end to the start (or swapping symmetric pairs), O(n). For Vietnamese or Chinese text, reverse by Unicode characters, not bytes.",
                Task::Sort => "Bubble sort swaps adjacent elements that are out of order: simple to read but O(n²). In real projects, prefer the built-in sort of your language.",
                Task::Max => "Scan the array once and keep the largest value seen so far: O(n) time and O(1) extra space.",
                Task::FizzBuzz => "A classic interview warm-up: print Fizz for multiples of 3, Buzz for multiples of 5, FizzBuzz for multiples of 15, otherwise the number itself.",
                Task::Gcd => "Euclid's algorithm uses GCD(a, b) = GCD(b, a mod b) and runs in O(log min(a, b)).",
                Task::LeapYear => "A leap year is divisible by 4 but not by 100, or divisible by 400. For example 2024 is a leap year, 1900 is not.",
                Task::BinarySearch => "Binary search only works on a sorted array: compare with the middle element and discard half each step, O(log n).",
            },
            OutLang::Zh => match self {
                Task::Hello => "最经典的第一个程序：在屏幕上输出 Hello, World!。",
                Task::Fibonacci => "斐波那契数列满足 F(0)=0、F(1)=1、F(n)=F(n-1)+F(n-2)。这个循环写法时间复杂度 O(n)，额外空间 O(1)。",
                Task::Factorial => "n! = 1 × 2 × ... × n，约定 0! = 1。循环写法时间复杂度 O(n)；n 很大时整数会溢出，需要用大整数类型。",
                Task::Prime => "素数是大于 1 且只能被 1 和自身整除的数。只需试除到平方根，时间复杂度 O(√n)。",
                Task::Reverse => "从尾到头遍历或交换对称位置即可反转字符串，时间复杂度 O(n)。处理中文或越南文时请按 Unicode 字符反转，而不是按字节。",
                Task::Sort => "冒泡排序比较相邻元素并交换逆序对，简单易懂但时间复杂度 O(n²)。实际项目中应优先使用语言自带的排序函数。",
                Task::Max => "遍历数组一遍并记录目前遇到的最大值，时间复杂度 O(n)，额外空间 O(1)。",
                Task::FizzBuzz => "经典面试题：能被 3 整除输出 Fizz，能被 5 整除输出 Buzz，能被 15 整除输出 FizzBuzz，其余输出数字本身。",
                Task::Gcd => "欧几里得算法利用 GCD(a, b) = GCD(b, a mod b)，时间复杂度 O(log min(a, b))。",
                Task::LeapYear => "闰年能被 4 整除但不能被 100 整除，或者能被 400 整除。例如 2024 年是闰年，1900 年不是。",
                Task::BinarySearch => "二分查找只能用于已排序的数组：每次与中间元素比较并排除一半，时间复杂度 O(log n)。",
            },
        }
    }

    fn snippet(self, lang: Lang) -> &'static str {
        match lang {
            Lang::Rust => rust::snippet(self),
            Lang::Python => python::snippet(self),
            Lang::JavaScript => javascript::snippet(self),
            Lang::Cpp => cpp::snippet(self),
            Lang::C => c::snippet(self),
            Lang::Java => java::snippet(self),
            Lang::Go => go::snippet(self),
        }
    }
}

/// Động từ cho thấy người dùng muốn code chứ không hỏi khái niệm.
const CODE_VERBS: &[&str] = &[
    "viet", "code", "lap trinh", "chuong trinh", "ham", "implement", "cai dat", "demo", "doan code",
    // tiếng Anh
    "write", "function", "program", "example", "snippet", "sample", "build",
    // tiếng Trung (token là chữ/bigram đơn)
    "写", "代码", "函数", "程序", "实现", "例子",
];

/// Động từ chỉ việc cần làm — dùng để nhận ra yêu cầu code chưa có mẫu.
const COMPUTE_VERBS: &[&str] = &[
    "tinh", "in", "kiem tra", "sap xep", "tim", "dao", "dem", "chuyen", "doi", "cong", "tru", "nhan", "chia", "tong",
    // tiếng Anh
    "calculate", "compute", "check", "print", "sort", "find", "reverse", "count", "sum", "convert", "test",
    // tiếng Trung
    "计算", "检查", "打印", "排序", "查找", "反转", "求和", "转换", "判断", "输出",
];

/// Cụm từ cho thấy người dùng đang *yêu cầu viết code* (không phải hỏi khái niệm).
/// Cố ý không có "viet ham" để "cách viết hàm trong python" vẫn được trả lời như câu khái niệm.
const REQUEST_PHRASES: &[&str] = &[
    "viet code",
    "viet chuong trinh",
    "code bang",
    "viet bang",
    "lap trinh bang",
    "code trong",
    "code voi",
    "code mau",
    "doan code",
    "viet doan code",
    // tiếng Anh
    "write code", "write a program", "write program", "write a function", "write function", "code example",
    "sample code", "example code", "code in", "write in", "program in",
    // tiếng Trung (token là chữ đơn hoặc bigram 2 chữ)
    "写", "代码", "函数", "程序",
];

enum LangProbe {
    Supported(Lang),
    Unsupported(&'static str),
    None,
}

/// Trả lời nếu câu hỏi là yêu cầu viết code; trả None để các tầng sau xử lý.
#[allow(dead_code)]
pub fn try_answer(raw: &str) -> Option<String> {
    try_answer_lang(raw, OutLang::Vi)
}

/// Như `try_answer` nhưng phần giải thích trả về theo ngôn ngữ `out`.
pub fn try_answer_lang(raw: &str, out: OutLang) -> Option<String> {
    let tokens: Vec<String> = fold_norm(raw).split_whitespace().map(|s| s.to_string()).collect();
    if tokens.is_empty() {
        return None;
    }
    let lang = probe_lang(raw, &tokens);
    let task = detect_task(&tokens);
    let code_verb = has_any(&tokens, CODE_VERBS);
    let request = has_any(&tokens, REQUEST_PHRASES) || has_any(&tokens, COMPUTE_VERBS);

    match (task, lang) {
        (Some(task), LangProbe::Supported(l)) => Some(render(task, l, false, out)),
        (Some(task), LangProbe::None) if code_verb => Some(render(task, Lang::Rust, true, out)),
        (Some(task), LangProbe::Unsupported(name)) if code_verb => Some(unsupported(name, Some(task), out)),
        (None, LangProbe::Unsupported(name)) if code_verb && request => Some(unsupported(name, None, out)),
        (None, LangProbe::Supported(l)) if code_verb && request => Some(unknown_task(Some(l), out)),
        (None, LangProbe::None)
            if request
                && has_any(
                    &tokens,
                    &["code", "doan code", "viet code", "lap trinh", "chuong trinh", "viet ham", "write code", "write a program", "write a function", "代码", "函数", "程序", "写"],
                ) =>
        {
            Some(generic_request(out))
        }
        (None, LangProbe::None)
            if has_any(&tokens, &["viet code", "viet chuong trinh", "viet ham", "code mau", "doan code", "write code", "write a program", "write a function", "write program", "代码", "程序", "函数"])
                && has_any(&tokens, COMPUTE_VERBS) =>
        {
            Some(unknown_task(None, out))
        }
        _ => None,
    }
}

fn has_phrase(tokens: &[String], phrase: &str) -> bool {
    let p: Vec<&str> = phrase.split(' ').collect();
    if p.is_empty() || p.len() > tokens.len() {
        return false;
    }
    tokens
        .windows(p.len())
        .any(|w| w.iter().zip(p.iter()).all(|(a, b)| a.as_str() == *b))
}

fn has_any(tokens: &[String], phrases: &[&str]) -> bool {
    phrases.iter().any(|p| has_phrase(tokens, p))
}

fn probe_lang(raw: &str, tokens: &[String]) -> LangProbe {
    let folded = fold(raw);
    let padded = format!(" {} ", tokens.join(" "));
    let has = |s: &str| padded.contains(&format!(" {} ", s));

    if folded.contains("c++") || folded.contains("c ++") || has("cpp") || has("c cong cong") {
        return LangProbe::Supported(Lang::Cpp);
    }
    if has("javascript") || has("js") || has("nodejs") || has("node js") {
        return LangProbe::Supported(Lang::JavaScript);
    }
    if has("typescript") {
        return LangProbe::Unsupported("TypeScript");
    }
    if has("java") {
        return LangProbe::Supported(Lang::Java);
    }
    if has("python") || has("python3") || has("py") {
        return LangProbe::Supported(Lang::Python);
    }
    if has("rust") || has("rustlang") || has("cargo") {
        return LangProbe::Supported(Lang::Rust);
    }
    if has("golang")
        || has("go lang")
        || has("ngon ngu go")
        || has("lap trinh go")
        || has("code go")
        || has("bang go")
        || has("viet go")
        || has("go language")
    {
        return LangProbe::Supported(Lang::Go);
    }
    for (name, key) in [("C#", "c#"), ("PHP", "php"), ("Ruby", "ruby"), ("Swift", "swift"), ("Kotlin", "kotlin")] {
        let hit = if key == "c#" { folded.contains("c#") || has("c sharp") } else { has(key) };
        if hit {
            return LangProbe::Unsupported(name);
        }
    }
    if has("ngon ngu c")
        || has("lap trinh c")
        || has("code c")
        || has("bang c")
        || has("viet c")
        || has("c language")
        || has("ngon ngu lap trinh c")
    {
        return LangProbe::Supported(Lang::C);
    }
    LangProbe::None
}

fn detect_task(tokens: &[String]) -> Option<Task> {
    // Bài cụ thể đứng trước để không bị các từ khoá rộng nuốt mất.
    if has_any(tokens, &["fizzbuzz", "fizz buzz"]) {
        return Some(Task::FizzBuzz);
    }
    if has_any(tokens, &["fibonacci", "fibo", "fibonaci", "斐波"]) {
        return Some(Task::Fibonacci);
    }
    if has_any(tokens, &["giai thua", "factorial", "阶乘"]) {
        return Some(Task::Factorial);
    }
    if has_any(tokens, &["ucln", "uoc chung lon nhat", "uoc so chung lon nhat", "gcd", "公约"]) {
        return Some(Task::Gcd);
    }
    if has_any(tokens, &["nam nhuan", "leap year", "leap", "闰年"]) {
        return Some(Task::LeapYear);
    }
    if has_any(tokens, &["tim kiem nhi phan", "binary search", "tim nhi phan", "二分"]) {
        return Some(Task::BinarySearch);
    }
    if has_any(tokens, &["nguyen to", "so nguyen to", "prime", "素数", "质数"]) {
        return Some(Task::Prime);
    }
    if has_any(
        tokens,
        &[
            "dao nguoc chuoi",
            "dao chuoi",
            "dao nguoc xau",
            "dao xau",
            "reverse string",
            "lat nguoc chuoi",
            "dao nguoc mot chuoi",
            "dao nguoc van ban",
            "reverse a string",
            "reverse",
            "反转",
        ],
    ) {
        return Some(Task::Reverse);
    }
    if has_any(tokens, &["sap xep", "sort", "noi bot", "bubble sort", "排序"]) {
        return Some(Task::Sort);
    }
    if has_any(
        tokens,
        &[
            "lon nhat trong mang",
            "max trong mang",
            "gia tri lon nhat",
            "tim max",
            "so lon nhat trong mang",
            "max cua mang",
            "phan tu lon nhat",
            "lon nhat cua mang",
            "tim so lon nhat",
            "max mang",
            "largest in array",
            "largest element",
            "maximum",
            "最大",
        ],
    ) {
        return Some(Task::Max);
    }
    if has_any(tokens, &["hello world", "xin chao the gioi", "hello word", "in hello", "hello"]) {
        return Some(Task::Hello);
    }
    None
}

fn render(task: Task, lang: Lang, defaulted: bool, out: OutLang) -> String {
    let mut s = String::new();
    let title = task.title_for(out);
    if defaulted {
        match out {
            OutLang::Vi => s.push_str(&format!(
                "Bạn chưa nói ngôn ngữ nên tôi viết bản Rust cho bài \"{}\" trước nhé. Tôi cũng có sẵn {}.\n\n",
                title,
                Lang::all_names()
            )),
            OutLang::En => s.push_str(&format!(
                "You didn't name a language, so here is a Rust version for \"{}\" first. I also have {}.\n\n",
                title,
                Lang::all_names()
            )),
            OutLang::Zh => s.push_str(&format!(
                "你没有指定语言，我先给出“{}”的 Rust 版本。我也有 {} 的示例。\n\n",
                title,
                Lang::all_names()
            )),
        }
    } else {
        match out {
            OutLang::Vi => s.push_str(&format!("Mã {} cho bài \"{}\":\n\n", lang.name(), title)),
            OutLang::En => s.push_str(&format!("{} code for \"{}\":\n\n", lang.name(), title)),
            OutLang::Zh => s.push_str(&format!("“{}”的 {} 代码：\n\n", title, lang.name())),
        }
    }
    s.push_str(&format!("```{}\n{}\n```\n\n", lang.fence(), task.snippet(lang).trim_end()));
    s.push_str(task.note_for(out));
    s
}

/// Người dùng nói muốn viết code nhưng chưa nêu bài toán hay ngôn ngữ cụ thể:
/// hỏi lại cho rõ thay vì để tầng truy hồi khớp bừa vào một mục tri thức về code.
fn generic_request(out: OutLang) -> String {
    let list = Task::all()
        .iter()
        .map(|t| format!("  • {}", t.title_for(out)))
        .collect::<Vec<_>>()
        .join("\n");
    match out {
        OutLang::Vi => format!(
            "Bạn muốn viết bài nào, bằng ngôn ngữ nào? Tôi có sẵn mẫu bằng {} cho {} bài:\n{list}\n\nVí dụ: \"viết hàm fibonacci bằng Python\" hoặc \"viết code sắp xếp mảng bằng C++\".",
            Lang::all_names(),
            Task::all().len()
        ),
        OutLang::En => format!(
            "Which task and language do you want? I have samples in {} for {} tasks:\n{list}\n\nExample: \"write a fibonacci function in Python\" or \"write bubble sort in C++\".",
            Lang::all_names(),
            Task::all().len()
        ),
        OutLang::Zh => format!(
            "你想写哪道题、用哪种语言？我有 {} 种语言的 {} 个示例：\n{list}\n\n例如：“用 Python 写一个斐波那契函数”或“用 C++ 写冒泡排序”。",
            Lang::all_names(),
            Task::all().len()
        ),
    }
}

fn unsupported(name: &str, task: Option<Task>, out: OutLang) -> String {
    match out {
        OutLang::Vi => match task {
            Some(t) => format!(
                "Tôi chưa có mẫu code {} cho bài \"{}\". Hiện tôi có sẵn mẫu bằng {} — bạn thử lại với một ngôn ngữ trong số đó nhé.",
                name,
                t.title(),
                Lang::all_names()
            ),
            None => format!(
                "Tôi chưa có mẫu code {}. Hiện tôi có sẵn mẫu bằng {}; bạn chỉ cần hỏi kiểu \"viết hàm fibonacci bằng Python\".",
                name,
                Lang::all_names()
            ),
        },
        OutLang::En => match task {
            Some(t) => format!(
                "I don't have a {} sample for \"{}\". I currently have samples in {} — please try one of those languages.",
                name,
                t.title_for(out),
                Lang::all_names()
            ),
            None => format!(
                "I don't have {} code samples yet. I have samples in {}; just ask something like \"write a fibonacci function in Python\".",
                name,
                Lang::all_names()
            ),
        },
        OutLang::Zh => match task {
            Some(t) => format!(
                "我还没有“{}”的 {} 示例代码。目前我有 {} 的示例——请换其中一种语言试试。",
                t.title_for(out),
                name,
                Lang::all_names()
            ),
            None => format!(
                "我还没有 {} 的示例代码。目前我有 {} 的示例；你可以这样问：“用 Python 写一个斐波那契函数”。",
                name,
                Lang::all_names()
            ),
        },
    }
}

fn unknown_task(lang: Option<Lang>, out: OutLang) -> String {
    let list = Task::all()
        .iter()
        .map(|t| format!("  • {}", t.title_for(out)))
        .collect::<Vec<_>>()
        .join("\n");
    match out {
        OutLang::Vi => {
            let lead = match lang {
                Some(l) => format!("Tôi chưa có mẫu {} cho yêu cầu đó.", l.name()),
                None => "Tôi chưa có mẫu cho yêu cầu đó.".to_string(),
            };
            format!(
                "{lead} Những bài tôi viết sẵn được:\n{list}\n\nVí dụ: \"viết hàm kiểm tra số nguyên tố bằng Python\" hoặc \"code sắp xếp mảng bằng C++\"."
            )
        }
        OutLang::En => {
            let lead = match lang {
                Some(l) => format!("I don't have a {} sample for that request yet.", l.name()),
                None => "I don't have a sample for that request yet.".to_string(),
            };
            format!(
                "{lead} Here are the tasks I can write:\n{list}\n\nExample: \"write a prime check function in Python\" or \"write bubble sort in C++\"."
            )
        }
        OutLang::Zh => {
            let lead = match lang {
                Some(l) => format!("我还没有这个需求的 {} 示例。", l.name()),
                None => "我还没有这个需求的示例。".to_string(),
            };
            format!(
                "{lead} 我可以写这些题目：\n{list}\n\n例如：“用 Python 写一个判断素数的函数”或“用 C++ 写冒泡排序”。"
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nhan_dien_ngon_ngu_va_bai_toan() {
        let a = try_answer("viết hàm fibonacci bằng python").unwrap();
        assert!(a.contains("```python") && a.contains("a, b = b, a + b"));
        let b = try_answer("Viết code kiểm tra số nguyên tố bằng C++").unwrap();
        assert!(b.contains("```cpp") && b.contains("bool"));
        let c = try_answer("viết hàm đảo ngược chuỗi trong javascript").unwrap();
        assert!(c.contains("```javascript"));
        let d = try_answer("code sắp xếp mảng tăng dần bằng java").unwrap();
        assert!(d.contains("```java"));
        let e = try_answer("viết code bằng go tính giai thừa").unwrap();
        assert!(e.contains("```go"));
        let f = try_answer("viết hàm kiểm tra số nguyên tố bằng c").unwrap();
        assert!(f.contains("```c\n"));
        let g = try_answer("viết chương trình fizzbuzz bằng rust").unwrap();
        assert!(g.contains("```rust"));
    }

    #[test]
    fn mac_dinh_rust_khi_khong_neu_ngon_ngu() {
        let a = try_answer("viết code tính giai thừa").unwrap();
        assert!(a.contains("```rust"));
        assert!(a.contains("Rust"));
    }

    #[test]
    fn khong_nham_go_voi_go_va_khong_chiem_cau_hoi_kien_thuc() {
        let a = try_answer("gõ code kiểm tra số nguyên tố").unwrap();
        assert!(a.contains("```rust"), "gõ không được hiểu là Go: {}", a);
        assert!(try_answer("python là gì").is_none());
        assert!(try_answer("cách viết hàm trong python").is_none());
        assert!(try_answer("bạn là ai").is_none());
        assert!(try_answer("2 cộng 3 nhân 4").is_none());
    }

    #[test]
    fn ngon_ngu_chua_ho_tro_duoc_noi_that() {
        let a = try_answer("viết code kiểm tra số nguyên tố bằng c#").unwrap();
        assert!(a.contains("C#") && a.contains("Rust"));
        let b = try_answer("viết code bằng php").unwrap();
        assert!(b.contains("PHP") && b.contains("Rust"));
        let c = try_answer("viết chương trình bằng ruby").unwrap();
        assert!(c.contains("Ruby"));
    }

    #[test]
    fn yeu_cau_chung_duoc_goi_y_bai_co_san_va_khong_nuot_cau_khai_niem() {
        let a = try_answer("viết code bằng python").unwrap();
        assert!(a.contains("Python") && a.contains("Fibonacci"));
        assert!(try_answer("code php là gì").is_none());
        assert!(try_answer("cách viết hàm trong python").is_none());
    }

    #[test]
    fn yeu_cau_ngoai_danh_sach_goi_y_bai_co_san() {
        let a = try_answer("viết hàm python tính tổng các số từ 1 đến n").unwrap();
        assert!(a.contains("Python") && a.contains("Fibonacci"));
    }

    #[test]
    fn yeu_cau_code_tieng_anh_va_tieng_trung() {
        let a = try_answer_lang("write a fibonacci function in python", OutLang::En).unwrap();
        assert!(a.contains("```python") && a.contains("Python code for"), "a = {}", a);
        assert!(a.contains("O(n) time"), "phải có ghi chú tiếng Anh: {}", a);
        let b = try_answer_lang("write a function to check prime in javascript", OutLang::En).unwrap();
        assert!(b.contains("```javascript") && b.contains("prime"));
        let c = try_answer_lang("用python写一个斐波那契函数", OutLang::Zh).unwrap();
        assert!(c.contains("```python") && c.contains("的 Python 代码"), "c = {}", c);
        assert!(c.contains("时间复杂度"), "phải có ghi chú tiếng Trung: {}", c);
        let d = try_answer_lang("用java写判断素数", OutLang::Zh).unwrap();
        assert!(d.contains("```java") && d.contains("素数"));
        let e = try_answer_lang("write code in php", OutLang::En).unwrap();
        assert!(e.contains("PHP") && e.contains("Rust"), "e = {}", e);
        let f = try_answer_lang("用php写斐波那契", OutLang::Zh).unwrap();
        assert!(f.contains("PHP") && f.contains("斐波那契"), "f = {}", f);
        let g = try_answer_lang("write a python program to reverse a string", OutLang::En).unwrap();
        assert!(g.contains("```python") && g.contains("reverse"), "g = {}", g);
    }

    #[test]
    fn yeu_cau_code_chung_chua_neu_bai_toan() {
        // "viết code" / "viết 1 đoạn code" chưa nêu bài toán: hỏi lại cho rõ, không trả về mục "code sạch".
        for q in ["viết code", "viết 1 đoạn code", "viết chương trình", "write code"] {
            let a = try_answer(q).unwrap_or_else(|| panic!("phải nhận ra yêu cầu code chung: {}", q));
            assert!(a.contains("Fibonacci"), "q = {} → {}", q, a);
            assert!(a.contains("Python") && a.contains("C++"), "q = {} → {}", q, a);
        }
        let en = try_answer_lang("write code", OutLang::En).unwrap();
        assert!(en.contains("Which task and language"), "en = {}", en);
        let zh = try_answer_lang("写代码", OutLang::Zh).unwrap();
        assert!(zh.contains("你想写哪道题"), "zh = {}", zh);
        // Câu khái niệm vẫn để tầng tri thức xử lý.
        assert!(try_answer("clean code là gì").is_none());
        assert!(try_answer("cách viết hàm trong python").is_none());
    }
}
