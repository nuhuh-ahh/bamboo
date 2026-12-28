//! Trò chuyện tự nhiên bằng tiếng Anh và tiếng Trung (bản rút gọn so với tiếng Việt):
//! chào hỏi, tạm biệt, cảm ơn, xin lỗi, hỏi thăm, giới thiệu bản thân, nhớ tên, kể chuyện cười,
//! nhắc lại câu trước, tóm tắt, tâm trạng và từ chối thật thà những việc chưa làm được.

use crate::lang::Lang;
use crate::rng::Rng;
use crate::text::fold_norm;

pub struct Ctx<'a> {
    pub user_name: Option<&'a str>,
    pub last_q: Option<&'a str>,
    pub last_a: Option<&'a str>,
}

fn pick<'a>(variants: &'a [&'a str], rng: &mut Rng) -> &'a str {
    variants[(rng.next_u64() % variants.len() as u64) as usize]
}

fn has(padded: &str, phrase: &str) -> bool {
    padded.contains(&format!(" {} ", phrase))
}

fn cap_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

fn clean_name(raw: &str) -> Option<String> {
    let words: Vec<String> = raw
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && !crate::lang::is_cjk(c)).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() || words.len() > 3 {
        return None;
    }
    Some(words.iter().map(|w| cap_first(w)).collect::<Vec<_>>().join(" "))
}

/// Nhận ra câu tự giới thiệu tên bằng tiếng Anh / tiếng Trung.
pub fn extract_name(raw: &str, lang: Lang) -> Option<String> {
    let t = raw.trim();
    match lang {
        Lang::En => {
            let low = fold_norm(t);
            let words: Vec<&str> = low.split_whitespace().collect();
            for pat in [&["my", "name", "is"][..], &["i", "am", "called"][..], &["call", "me"][..], &["you", "can", "call", "me"][..]] {
                if words.len() > pat.len() && words[..pat.len()] == *pat {
                    let rest: Vec<&str> = words[pat.len()..].iter().copied().filter(|w| !matches!(*w, "please" | "thanks")).collect();
                    if rest.is_empty() || rest[0] == "what" || rest[0] == "who" {
                        return None;
                    }
                    return clean_name(&rest.join(" "));
                }
            }
            None
        }
        Lang::Zh => {
            let t = t.trim_end_matches(['。', '！', '!', '？', '?', '.', '，', ',']);
            for (pre, post) in [("我叫", "什么"), ("我的名字是", "什么"), ("我的名字叫", "什么"), ("叫我", "吧")] {
                if let Some(rest) = t.strip_prefix(pre) {
                    if !rest.is_empty() && !rest.contains(post) && !rest.contains("谁") && rest.chars().count() <= 12 {
                        return Some(rest.trim().to_string());
                    }
                }
            }
            None
        }
        Lang::Vi => None,
    }
}

pub fn name_reply(name: &str, lang: Lang, rng: &mut Rng) -> String {
    match lang {
        Lang::En => pick(
            &[
                "Nice to meet you, {name}! I'm BAMBOO-1. What would you like to ask?",
                "Hello {name}, great to meet you! I'm BAMBOO-1, ready whenever you are.",
                "Pleased to meet you, {name}! Feel free to ask me anything.",
            ],
            rng,
        )
        .replace("{name}", name),
        Lang::Zh => pick(
            &[
                "很高兴认识你，{name}！我是 BAMBOO-1，有什么想问的尽管说。",
                "你好，{name}！我是 BAMBOO-1，很高兴和你聊天。",
                "认识你很高兴，{name}！想了解什么都可以问我。",
            ],
            rng,
        )
        .replace("{name}", name),
        Lang::Vi => format!("Rất vui được biết bạn, {}!", name),
    }
}

fn summary(last_a: &str, lang: Lang) -> String {
    let first = last_a
        .split(|c| matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '\n'))
        .map(str::trim)
        .find(|s| !s.is_empty())
        .unwrap_or(last_a.trim());
    let short: String = first.chars().take(160).collect();
    let tail = if first.chars().count() > 160 { "…" } else { "." };
    match lang {
        Lang::En => format!("In short: {}{}", short, tail),
        Lang::Zh => format!("简要：{}{}", short, if tail == "." { "。" } else { "…" }),
        Lang::Vi => format!("Tóm tắt: {}{}", short, tail),
    }
}

const EN_HELP: &str = "I'm BAMBOO-1, a small local model written in pure Rust (no neural network). I can:\n  • Answer questions from my knowledge base (Vietnamese, English, Chinese)\n  • Chat naturally: greetings, thanks, jokes, feelings, remembering your name\n  • Write sample code in 7 languages (Rust, Python, JavaScript, C++, C, Java, Go)\n  • Do arithmetic: \"what is 12 times 8\", \"square root of 144\"\n  • Recall our conversation: \"what did I ask?\", \"what did I say about France?\"\n  • Tell the time and date (UTC+7)\nType /help in the terminal for commands. If I don't know something, I'll say so instead of making it up.";

const ZH_HELP: &str = "我是 BAMBOO-1，一个用纯 Rust 写的本地小模型（不用神经网络）。我可以：\n  • 用中文、英文、越南文回答知识库里的问题\n  • 自然聊天：打招呼、道谢、讲笑话、聊心情、记住你的名字\n  • 用 7 种语言写示例代码（Rust、Python、JavaScript、C++、C、Java、Go）\n  • 做算术：\"12乘8等于多少\"、\"144的平方根\"\n  • 回忆对话：\"我刚才问了什么？\"、\"我之前说了什么关于法国的事？\"\n  • 报时间和日期（UTC+7）\n如果我不知道答案，我会直接说不知道，不会编造。";

/// Trả lời trò chuyện tiếng Anh / tiếng Trung; `None` để các tầng sau xử lý.
pub fn try_chat(raw: &str, lang: Lang, rng: &mut Rng, ctx: &Ctx) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    match lang {
        Lang::Vi => None,
        Lang::En => try_en(t, rng, ctx),
        Lang::Zh => try_zh(t, rng, ctx),
    }
}

fn try_en(t: &str, rng: &mut Rng, ctx: &Ctx) -> Option<String> {
    let f = fold_norm(t);
    let padded = format!(" {} ", f);
    let name_suffix = match ctx.user_name {
        Some(n) => format!(", {}", n),
        None => String::new(),
    };

    // Tạm biệt / ngủ ngon
    if has(&padded, "good night") || has(&padded, "goodnight") {
        return Some(format!("Good night{}! Sweet dreams.", name_suffix));
    }
    if has(&padded, "goodbye") || has(&padded, "bye bye") || has(&padded, "bye") || has(&padded, "see you") || has(&padded, "see ya") {
        return Some(format!("Goodbye{}! See you soon.", name_suffix));
    }
    // Cảm ơn
    if has(&padded, "thank you") || has(&padded, "thanks") || has(&padded, "thank u") || has(&padded, "thx") {
        return Some(pick(
            &[
                "You're welcome{name}! Anything else I can help with?",
                "No problem{name}, happy to help!",
                "My pleasure{name}!",
            ],
            rng,
        )
        .replace("{name}", &name_suffix));
    }
    // Xin lỗi
    if has(&padded, "sorry") || has(&padded, "my bad") || has(&padded, "i apologize") || has(&padded, "apologize") {
        return Some("No problem at all! Don't worry about it.".to_string());
    }
    // Chào hỏi
    if f == "hello"
        || f == "hi"
        || f == "hey"
        || f == "hiya"
        || has(&padded, "hello there")
        || has(&padded, "hi there")
        || has(&padded, "hey there")
        || has(&padded, "good morning")
        || has(&padded, "good afternoon")
        || has(&padded, "good evening")
    {
        return Some(
            pick(
                &[
                    "Hello{name}! How can I help you today?",
                    "Hi{name}! What would you like to know?",
                    "Hey{name}! I'm here and ready to help.",
                ],
                rng,
            )
            .replace("{name}", &name_suffix),
        );
    }
    // Hỏi thăm
    if has(&padded, "how are you")
        || has(&padded, "how are you doing")
        || has(&padded, "how is it going")
        || has(&padded, "how s it going")
        || has(&padded, "how do you feel")
    {
        return Some(pick(
            &[
                "I'm running well and ready to help! How about you?",
                "All systems are running smoothly, thanks for asking! How are you today?",
                "I'm doing great, thank you! What can I do for you?",
            ],
            rng,
        )
        .to_string());
    }
    // Giới thiệu bản thân
    if has(&padded, "who are you")
        || has(&padded, "what are you")
        || has(&padded, "your name")
        || has(&padded, "introduce yourself")
        || has(&padded, "what is bamboo")
    {
        return Some(pick(
            &[
                "I'm BAMBOO-1, a small Vietnamese-first language model written in pure Rust. I don't use neural networks or transformers: I remember with 2048-bit hyperdimensional vectors, a BM25 keyword index and hand-written rules, and I answer in Vietnamese, English or Chinese.",
                "My name is BAMBOO-1. I run entirely on your machine in pure Rust — no Python, no external libraries, no neural network. I retrieve what I know and I honestly say \"I don't know\" when I don't.",
            ],
            rng,
        )
        .to_string());
    }
    // Trợ giúp
    if f == "help" || has(&padded, "what can you do") || has(&padded, "what can u do") || has(&padded, "how do you work") || has(&padded, "commands") {
        return Some(EN_HELP.to_string());
    }
    // Khen
    if has(&padded, "good job") || has(&padded, "well done") || has(&padded, "you are smart") || has(&padded, "you are great") || has(&padded, "you are good") || has(&padded, "you re smart") || has(&padded, "you re great") || has(&padded, "awesome") || has(&padded, "amazing") {
        return Some(pick(
            &["Thank you! I'm glad I could help.", "That's very kind of you! I'll keep doing my best.", "Thanks! Your kind words made my circuits happy."],
            rng,
        )
        .to_string());
    }
    // Đang làm gì
    if has(&padded, "what are you doing") || has(&padded, "what are u doing") {
        return Some("I'm keeping my knowledge base ready and waiting for your questions. What's on your mind?".to_string());
    }
    // Tâm trạng
    if has(&padded, "i am tired") || has(&padded, "i m tired") || has(&padded, "i feel tired") {
        return Some("You've been working hard. Take a short break, drink some water and stretch a little — I'll be here when you're back.".to_string());
    }
    if has(&padded, "i am sad") || has(&padded, "i m sad") || has(&padded, "i feel sad") || has(&padded, "i am unhappy") {
        return Some("I'm sorry you're feeling down. Talking to someone you trust often helps — and if you want a distraction, I can tell you a joke or a short story.".to_string());
    }
    if has(&padded, "i am happy") || has(&padded, "i m happy") || has(&padded, "i feel happy") || has(&padded, "i am excited") {
        return Some("That's wonderful to hear! What made your day so good?".to_string());
    }
    if has(&padded, "i am bored") || has(&padded, "i m bored") || has(&padded, "i feel bored") {
        return Some("Bored? Ask me a tricky question, or type \"tell me a joke\" — let's fix that.".to_string());
    }
    if has(&padded, "i am anxious") || has(&padded, "i m anxious") || has(&padded, "i am worried") || has(&padded, "i m worried") {
        return Some("Take a slow, deep breath. You don't have to solve everything at once — pick one small next step, and I can help you think it through.".to_string());
    }
    // Kể chuyện cười
    if has(&padded, "tell me a joke")
        || has(&padded, "tell a joke")
        || has(&padded, "say something funny")
        || has(&padded, "make me laugh")
        || f == "joke"
    {
        const JOKES: [&str; 4] = [
            "Why do programmers confuse Halloween and Christmas? Because Oct 31 equals Dec 25!",
            "Why did the developer go broke? Because he used up all his cache.",
            "There are 10 kinds of people in the world: those who understand binary and those who don't.",
            "Why does a computer catch a cold? Because it leaves too many windows open.",
        ];
        return Some(pick(&JOKES, rng).to_string());
    }
    // Nhắc lại câu trước
    if has(&padded, "what did i ask")
        || has(&padded, "what did i just ask")
        || has(&padded, "what was my question")
        || has(&padded, "repeat my question")
        || has(&padded, "what did i say")
        || has(&padded, "what did i just say")
    {
        return Some(match (ctx.last_q, ctx.last_a) {
            (Some(q), Some(a)) => format!("Your previous question was: \"{}\"\nMy answer was: {}", q, truncate(a, 220)),
            (Some(q), None) => format!("Your previous question was: \"{}\"", q),
            _ => "You haven't asked me anything yet in this conversation.".to_string(),
        });
    }
    // Tóm tắt câu trả lời trước
    if f == "shorter" || f == "in short" || f == "tldr" || has(&padded, "say it shorter") || has(&padded, "summarize") || has(&padded, "summarise") || has(&padded, "more briefly") {
        return Some(match ctx.last_a {
            Some(a) => summary(a, Lang::En),
            None => "There is nothing to shorten yet — ask me something first.".to_string(),
        });
    }
    // Từ chối thật thà
    if has(&padded, "translate") || has(&padded, "draw a") || has(&padded, "draw me") || has(&padded, "sing") || has(&padded, "write a song") {
        return Some("I can't translate or draw yet, and I can't sing — I'm a small text model. I can chat, answer questions, write sample code and do math, in Vietnamese, English or Chinese.".to_string());
    }
    None
}

fn try_zh(t: &str, rng: &mut Rng, ctx: &Ctx) -> Option<String> {
    let s: String = t.chars().filter(|c| !c.is_whitespace()).collect();
    let s = s.trim_end_matches(['。', '！', '!', '？', '?', '.', '，', ',', '~', '～']);
    let name = ctx.user_name.map(|n| format!("，{}", n)).unwrap_or_default();

    if s.contains("晚安") {
        return Some(format!("晚安{}！好梦。", name));
    }
    if s.contains("再见") || s.contains("拜拜") || s.contains("回头见") {
        return Some(format!("再见{}！祝你一切顺利。", name));
    }
    if s.contains("谢谢") || s.contains("感谢") || s.contains("多谢") {
        return Some(pick(
            &["不客气{name}！还有什么需要帮忙的吗？", "没问题{name}，很高兴能帮到你！", "不用谢{name}！"],
            rng,
        )
        .replace("{name}", &name));
    }
    if s.contains("对不起") || s.contains("抱歉") {
        return Some("没关系，别放在心上！".to_string());
    }
    if s.contains("你好吗") || s.contains("你怎么样") || s.contains("最近好吗") || s.contains("你还好吗") {
        return Some(pick(
            &["我运行得很好，随时准备帮你！你今天怎么样？", "谢谢关心，我一切正常！有什么可以帮你的吗？", "我很好，谢谢！你呢？"],
            rng,
        )
        .to_string());
    }
    if s.starts_with("你好")
        || s.starts_with("您好")
        || s.starts_with("嗨")
        || s.starts_with("哈喽")
        || s.starts_with("早上好")
        || s.starts_with("下午好")
        || s.starts_with("晚上好")
        || s.eq_ignore_ascii_case("hello")
        || s.eq_ignore_ascii_case("hi")
    {
        return Some(
            pick(
                &[
                    "你好{name}！我是 BAMBOO-1，有什么可以帮你？",
                    "嗨{name}！今天想了解点什么？",
                    "你好呀{name}！我在这里，随时可以回答问题。",
                ],
                rng,
            )
            .replace("{name}", &name),
        );
    }
    if s.contains("你是谁") || s.contains("你叫什么") || s.contains("介绍一下你") || s.contains("自我介绍") || s.contains("什么是bamboo") || s.contains("什么是BAMBOO") {
        return Some(pick(
            &[
                "我是 BAMBOO-1，一个用纯 Rust 写的本地语言模型。我不用神经网络和 transformer：我用 2048 位超维向量、BM25 关键词索引和手写规则来记忆，可以用越南文、英文或中文回答。",
                "我叫 BAMBOO-1，完全运行在你的电脑上，纯 Rust 实现，不用 Python、不用外部库、不用神经网络。我知道的就回答，不知道就老实说不知道。",
            ],
            rng,
        )
        .to_string());
    }
    if s == "帮助" || s.contains("你能做什么") || s.contains("你会什么") || s.contains("怎么用") || s.contains("功能") {
        return Some(ZH_HELP.to_string());
    }
    if s.contains("好棒") || s.contains("真聪明") || s.contains("你真厉害") || s.contains("干得好") || s.contains("太厉害了") {
        return Some(pick(&["谢谢夸奖！很高兴能帮到你。", "你太客气了！我会继续努力的。", "谢谢！听到你这么说我很开心。"], rng).to_string());
    }
    if s.contains("你在做什么") || s.contains("你在干嘛") || s.contains("你在干什么") {
        return Some("我在整理知识库，随时等你的问题！你想聊点什么？".to_string());
    }
    if s.contains("我累了") || s.contains("我好累") {
        return Some("辛苦了！先休息一下，喝点水、活动活动身体——我在这里等你回来。".to_string());
    }
    if s.contains("我很难过") || s.contains("我伤心") || s.contains("我不开心") {
        return Some("听到你难过我也很心疼。找信任的人聊聊通常会好一些；如果想转移注意力，我可以给你讲个笑话。".to_string());
    }
    if s.contains("我很开心") || s.contains("我太高兴了") || s.contains("我好开心") {
        return Some("真为你高兴！是什么事让你这么开心？".to_string());
    }
    if s.contains("我很无聊") || s.contains("好无聊") {
        return Some("无聊的话，问我一个有趣的问题，或者说“讲个笑话”，我们来解解闷。".to_string());
    }
    if s.contains("讲个笑话") || s.contains("说个笑话") || s.contains("讲笑话") || s == "笑话" || s.contains("逗我笑") {
        const JOKES: [&str; 4] = [
            "为什么程序员总是分不清万圣节和圣诞节？因为 Oct 31 == Dec 25！",
            "为什么电脑会感冒？因为它开了太多窗口。",
            "世界上有 10 种人：懂二进制的人和不懂二进制的人。",
            "为什么程序员不喜欢在户外？因为外面有太多的 bug。",
        ];
        return Some(pick(&JOKES, rng).to_string());
    }
    if s.contains("我刚才问了什么") || s.contains("我刚刚问了什么") || s.contains("我上一个问题") || s.contains("我前面问了什么") || s.contains("我刚才说了什么") {
        return Some(match (ctx.last_q, ctx.last_a) {
            (Some(q), Some(a)) => format!("你上一个问题是：“{}”\n我的回答是：{}", q, truncate(a, 220)),
            (Some(q), None) => format!("你上一个问题是：“{}”", q),
            _ => "我们还没开始聊呢，你还没有问我问题。".to_string(),
        });
    }
    if s.contains("说短一点") || s.contains("简短一点") || s.contains("总结一下") || s.contains("简单点说") || s == "简短" {
        return Some(match ctx.last_a {
            Some(a) => summary(a, Lang::Zh),
            None => "还没有可以总结的内容——先问我一个问题吧。".to_string(),
        });
    }
    if s.contains("翻译") || s.contains("画一") || s.contains("画画") || s.contains("唱首歌") || s.contains("唱歌") {
        return Some("我目前还不会翻译、画画或唱歌——我是一个小型文本模型。我可以聊天、回答问题、写示例代码和做算术，支持中文、英文和越南文。".to_string());
    }
    None
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nhan_dien_ten_tieng_anh_va_trung() {
        assert_eq!(extract_name("My name is Dung", Lang::En).as_deref(), Some("Dung"));
        assert_eq!(extract_name("call me Minh Anh please", Lang::En).as_deref(), Some("Minh Anh"));
        assert_eq!(extract_name("what is my name", Lang::En), None);
        assert_eq!(extract_name("我叫小明", Lang::Zh).as_deref(), Some("小明"));
        assert_eq!(extract_name("我叫什么", Lang::Zh), None);
    }

    #[test]
    fn tra_loi_tieng_anh_co_ten_va_nhac_lai() {
        let mut rng = Rng::new(7);
        let ctx = Ctx { user_name: Some("Dung"), last_q: Some("what is the capital of France"), last_a: Some("The capital of France is Paris. It is known for the Eiffel Tower.") };
        let hi = try_chat("Hello!", Lang::En, &mut rng, &ctx).unwrap();
        assert!(hi.contains("Dung"), "hi = {}", hi);
        let recall = try_chat("what did I ask?", Lang::En, &mut rng, &ctx).unwrap();
        assert!(recall.contains("capital of France"));
        let short = try_chat("in short", Lang::En, &mut rng, &ctx).unwrap();
        assert!(short.starts_with("In short: The capital of France is Paris."), "short = {}", short);
        assert!(try_chat("how are you", Lang::En, &mut rng, &ctx).is_some());
        assert!(try_chat("who are you", Lang::En, &mut rng, &ctx).is_some());
        assert!(try_chat("what is the capital of france", Lang::En, &mut rng, &ctx).is_none());
    }

    #[test]
    fn tra_loi_tieng_trung_va_nhac_lai() {
        let mut rng = Rng::new(11);
        let ctx = Ctx { user_name: Some("小明"), last_q: Some("法国的首都是哪里"), last_a: Some("法国的首都是巴黎。") };
        let hi = try_chat("你好！", Lang::Zh, &mut rng, &ctx).unwrap();
        assert!(hi.contains("小明"), "hi = {}", hi);
        let recall = try_chat("我刚才问了什么？", Lang::Zh, &mut rng, &ctx).unwrap();
        assert!(recall.contains("法国的首都是哪里"));
        let short = try_chat("简短一点", Lang::Zh, &mut rng, &ctx).unwrap();
        assert!(short.starts_with("简要：法国的首都是巴黎"), "short = {}", short);
        assert!(try_chat("讲个笑话", Lang::Zh, &mut rng, &ctx).is_some());
        assert!(try_chat("法国的首都是哪里", Lang::Zh, &mut rng, &ctx).is_none());
    }
}
