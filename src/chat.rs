//! Kỹ năng trò chuyện tự nhiên: chào hỏi, cảm ơn, tạm biệt, cảm xúc, khen chê,
//! chuyện cười, nhớ tên người dùng, nhắc lại câu trước, tóm tắt câu trả lời...
//!
//! Mỗi nhóm có nhiều biến thể, chọn theo bộ sinh ngẫu nhiên tất định để cùng một
//! câu hỏi lặp lại vẫn có câu trả lời khác nhau, không bị máy móc.

use crate::rng::Rng;
use crate::rules::{vn_now, HELP_TEXT, WD};
use crate::text::fold;

pub struct Ctx<'a> {
    pub user_name: Option<&'a str>,
    pub last_q: Option<&'a str>,
    pub last_a: Option<&'a str>,
}

/// Các tiểu từ lịch sự thường bị thêm vào cuối câu, bỏ đi khi so khớp.
const FILLERS: &[&str] = &["oi", "a", "nha", "nhe", "nhi", "vay", "luon", "that", "cuc", "ak", "ah", "ha", "da", "voi"];

fn canon(fnorm: &str) -> String {
    fnorm
        .split_whitespace()
        .filter(|t| !FILLERS.contains(t))
        .collect::<Vec<_>>()
        .join(" ")
}

fn has_phrase(padded: &str, phrase: &str) -> bool {
    padded.contains(&format!(" {} ", phrase))
}

fn in_list(c: &str, list: &[&str]) -> bool {
    list.iter().any(|x| *x == c)
}

fn pick<'a>(variants: &'a [&'a str], rng: &mut Rng) -> &'a str {
    variants[(rng.next_u64() % variants.len() as u64) as usize]
}

fn personalize(text: &str, name: Option<&str>) -> String {
    match name {
        Some(n) => text.replacen("Chào bạn", &format!("Chào {}", n), 1).replacen("Xin chào", &format!("Chào {}", n), 1),
        None => text.to_string(),
    }
}

/// Trả lời cho câu giới thiệu tên, ví dụ "tôi tên là Dũng".
pub fn name_reply(name: &str, rng: &mut Rng) -> String {
    const REPLIES: [&str; 3] = [
        "Rất vui được biết bạn, {name}! Tôi là BAMBOO-1. Bạn muốn hỏi tôi điều gì?",
        "Chào {name}! Tôi là BAMBOO-1, rất vui được trò chuyện cùng bạn.",
        "Rất vui được làm quen với {name}! Cứ hỏi tôi bất cứ điều gì bạn tò mò nhé.",
    ];
    pick(&REPLIES, rng).replace("{name}", name)
}

/// Nhận ra câu tự giới thiệu tên và lấy tên người dùng (giữ nguyên dấu tiếng Việt).
pub fn extract_name(raw: &str) -> Option<String> {
    let words: Vec<String> = raw
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    let folded: Vec<String> = words.iter().map(|w| fold(w)).collect();
    let start = if folded.len() >= 3
        && matches!(folded[0].as_str(), "toi" | "minh" | "em" | "tui")
        && folded[1] == "ten"
        && folded[2] == "la"
    {
        3
    } else if folded.len() >= 3
        && matches!(folded[0].as_str(), "toi" | "minh" | "em" | "tui")
        && folded[1] == "ten"
    {
        // "mình tên Dũng" — thiếu chữ "là" vẫn là cách nói tự nhiên
        2
    } else if folded.len() >= 3
        && folded[0] == "ten"
        && matches!(folded[1].as_str(), "toi" | "minh" | "em")
        && folded[2] == "la"
    {
        3
    } else if folded.len() >= 3 && folded[0] == "ten" && matches!(folded[1].as_str(), "toi" | "minh" | "em") {
        2
    } else if folded.len() >= 4 && folded[0] == "cu" && folded[1] == "goi" && folded[2] == "toi" && folded[3] == "la" {
        4
    } else {
        return None;
    };

    const NOT_NAMES: &[&str] = &["gi", "ai", "nao", "khong", "chua", "vay", "the", "day"];
    let mut name_words: Vec<&str> = Vec::new();
    for (w, f) in words[start..].iter().zip(&folded[start..]) {
        if FILLERS.contains(&f.as_str()) || NOT_NAMES.contains(&f.as_str()) {
            break;
        }
        if !w.chars().all(|c| c.is_alphabetic()) {
            break;
        }
        name_words.push(w.as_str());
        if name_words.len() == 3 {
            break;
        }
    }
    if name_words.is_empty() {
        return None;
    }
    let name = name_words.join(" ");
    let mut chars = name.chars();
    let first = chars.next()?.to_uppercase().collect::<String>();
    Some(format!("{}{}", first, chars.as_str()))
}

/// Trả lời cho một câu trò chuyện xã giao; trả None để các tầng sau xử lý.
pub fn try_chat(fnorm: &str, rng: &mut Rng, ctx: &Ctx) -> Option<String> {
    if fnorm.is_empty() {
        return None;
    }
    let c = canon(fnorm);
    let padded = format!(" {} ", fnorm);
    let name = ctx.user_name;

    // 1. Tạm biệt — kiểm tra trước lời chào vì "chào nhé" là lời tạm biệt.
    if has_phrase(&padded, "tam biet")
        || has_phrase(&padded, "hen gap lai")
        || has_phrase(&padded, "goodbye")
        || has_phrase(&padded, "bye")
        || has_phrase(&padded, "see you")
        || has_phrase(&padded, "di nhe")
        || has_phrase(&padded, "nghi nhe")
        || has_phrase(&padded, "pp")
        || (fnorm.starts_with("chao") && has_phrase(&padded, "nhe") && !has_phrase(&padded, "buoi"))
    {
        return Some(pick(FAREWELL, rng).to_string());
    }

    // 2. Cảm ơn
    if c.starts_with("cam on") || c.starts_with("thank") || c == "tks" || c == "biet on" {
        return Some(pick(THANKS, rng).to_string());
    }

    // 3. Chào hỏi
    if in_list(&c, GREETINGS) {
        return Some(personalize(pick(GREETING_REPLIES, rng), name));
    }
    if c.starts_with("chao buoi")
        || c.starts_with("good morning")
        || c.starts_with("good afternoon")
        || c.starts_with("good evening")
    {
        return Some(personalize(&time_greeting(rng), name));
    }

    // 4. Hỏi thăm sức khỏe, nhờ hướng dẫn, hỏi danh tính (câu toàn từ dừng nên không qua truy hồi)
    if in_list(&c, HOW_ARE_YOU) {
        return Some(pick(HOW_ARE_YOU_REPLIES, rng).to_string());
    }
    if in_list(&c, HELP_PHRASES) {
        return Some(HELP_TEXT.to_string());
    }
    if in_list(&c, IDENTITY_PHRASES) {
        return Some(pick(IDENTITY_REPLIES, rng).to_string());
    }

    // 5. Chúc ngủ ngon, lời chúc
    if has_phrase(&padded, "ngu ngon") || in_list(&c, &["di ngu", "di ngu thoi", "di ngu day", "ngu thoi"]) {
        return Some(pick(GOODNIGHT_REPLIES, rng).to_string());
    }
    if in_list(&c, GOOD_WISHES) {
        return Some(pick(GOOD_WISHES_REPLIES, rng).to_string());
    }

    // 6. Khen, chê, xin lỗi, ừ/ok
    if in_list(&c, COMPLIMENTS) {
        return Some(pick(COMPLIMENT_REPLIES, rng).to_string());
    }
    if in_list(&c, INSULTS) {
        return Some(pick(INSULT_REPLIES, rng).to_string());
    }
    if in_list(&c, APOLOGIES) {
        return Some(pick(APOLOGY_REPLIES, rng).to_string());
    }
    if in_list(&c, ACKS) {
        return Some(pick(ACK_REPLIES, rng).to_string());
    }

    // 7. Cảm xúc của người dùng
    if let Some(mood) = detect_mood(&padded) {
        return Some(pick(mood_replies(mood), rng).to_string());
    }

    // 8. Kể chuyện cười / kể chuyện
    let wants_joke = has_phrase(&padded, "chuyen cuoi")
        || has_phrase(&padded, "chuyen vui")
        || has_phrase(&padded, "chuyen hai")
        || has_phrase(&padded, "joke")
        || has_phrase(&padded, "cuoi mot cai")
        || has_phrase(&padded, "lam toi cuoi")
        || has_phrase(&padded, "ke cho toi cuoi");
    let wants_story =
        has_phrase(&padded, "ke chuyen") || has_phrase(&padded, "ke mot cau chuyen") || has_phrase(&padded, "ke cau chuyen");
    if wants_joke {
        let intro = pick(JOKE_INTROS, rng);
        let joke = pick(JOKES, rng);
        return Some(format!("{} {}", intro, joke));
    }
    if wants_story {
        let intro = pick(STORY_INTROS, rng);
        let story = pick(STORIES, rng);
        return Some(format!("{} {}", intro, story));
    }

    // 9. Tóm tắt câu trả lời trước / nhắc lại câu hỏi trước
    if in_list(&c, SHORTEN_PHRASES) {
        return Some(shorten(ctx.last_a));
    }
    if in_list(&c, RECALL_PHRASES) {
        return Some(recall(ctx));
    }

    // 10. Dịch tự do, vẽ ảnh, hát — nói thật là chưa làm được
    if has_phrase(&padded, "translate")
        || (has_phrase(&padded, "dich")
            && (has_phrase(&padded, "sang tieng anh")
                || has_phrase(&padded, "sang tieng viet")
                || has_phrase(&padded, "sang tieng")
                || has_phrase(&padded, "giup toi dich")))
    {
        return Some(pick(TRANSLATE_REPLIES, rng).to_string());
    }
    if in_list(&c, ENGLISH_PHRASES) {
        return Some(pick(ENGLISH_REPLIES, rng).to_string());
    }
    if in_list(&c, DRAW_PHRASES) {
        return Some(pick(DRAW_REPLIES, rng).to_string());
    }
    if in_list(&c, SING_PHRASES) {
        return Some(pick(SING_REPLIES, rng).to_string());
    }

    // 11. Các câu hỏi xã giao khác
    if in_list(&c, EAT_PHRASES) {
        return Some(pick(EAT_REPLIES, rng).to_string());
    }
    if in_list(&c, TODAY_PHRASES) {
        let (_, _, _, _, _, wd) = vn_now();
        let tail = pick(TODAY_TAILS, rng);
        return Some(format!("Hôm nay là {}. {}", WD[wd], tail));
    }
    if in_list(&c, DOING_PHRASES) {
        return Some(pick(DOING_REPLIES, rng).to_string());
    }
    if in_list(&c, EMOTION_PHRASES) {
        return Some(pick(EMOTION_REPLIES, rng).to_string());
    }
    if in_list(&c, LOVE_PHRASES) {
        return Some(pick(LOVE_REPLIES, rng).to_string());
    }
    if in_list(&c, LOVE_PHILO_PHRASES) {
        return Some(pick(LOVE_PHILO_REPLIES, rng).to_string());
    }
    if in_list(&c, HOBBY_PHRASES) {
        return Some(pick(HOBBY_REPLIES, rng).to_string());
    }
    if in_list(&c, HUMAN_PHRASES) {
        return Some(pick(HUMAN_REPLIES, rng).to_string());
    }
    if in_list(&c, GENDER_PHRASES) {
        return Some("Tôi không có giới tính — tôi chỉ là một chương trình viết bằng Rust. Bạn cứ gọi tôi là BAMBOO-1 nhé.".to_string());
    }
    if in_list(&c, LOVER_PHRASES) {
        return Some(pick(LOVER_REPLIES, rng).to_string());
    }
    if in_list(&c, RICE_PHRASES) {
        return Some("Tôi không ăn được cơm, nhưng cảm ơn bạn đã hỏi thăm! Bạn nhớ ăn đúng bữa nhé.".to_string());
    }
    if in_list(&c, SLEEP_PHRASES) {
        return Some("Tôi chạy suốt ngày đêm, không cần ngủ. Còn bạn thì nên ngủ đủ giấc nhé!".to_string());
    }
    None
}

// ---------------------------------------------------------------------------
// Bảng câu và biến thể
// ---------------------------------------------------------------------------

const GREETINGS: &[&str] = &[
    "xin chao",
    "chao",
    "chao ban",
    "hello",
    "hi",
    "helo",
    "hallo",
    "alo",
    "hey",
    "chao em",
    "chao anh",
    "chao chi",
    "hello ban",
    "hi ban",
    "xin chao ban",
    "chao moi nguoi",
    "chao ca nha",
    "hi there",
    "hello there",
    "ban",
    "em",
    "chao tat ca",
    "hello moi nguoi",
];

const GREETING_REPLIES: &[&str] = &[
    "Chào bạn! Tôi là BAMBOO-1, rất vui được trò chuyện cùng bạn. Bạn muốn hỏi tôi điều gì?",
    "Chào bạn! Hôm nay bạn muốn trò chuyện về điều gì?",
    "Xin chào! Tôi đang sẵn sàng đây. Bạn cứ hỏi tôi bất cứ điều gì nhé.",
    "Chào bạn, rất vui được gặp bạn! Bạn cần tôi giúp gì không?",
];

const FAREWELL: &[&str] = &[
    "Tạm biệt bạn! Hẹn gặp lại bạn lần sau nhé.",
    "Chào bạn nhé! Chúc bạn một ngày thật vui vẻ.",
    "Tạm biệt! Khi nào cần, bạn cứ quay lại trò chuyện với tôi nhé.",
];

const THANKS: &[&str] = &[
    "Không có gì đâu! Giúp được bạn là tôi vui rồi.",
    "Rất vui vì giúp được bạn. Cần gì bạn cứ hỏi nhé!",
    "Cảm ơn bạn! Được trò chuyện với bạn cũng là điều tôi thích.",
    "Không cần khách sáo đâu. Tôi luôn ở đây khi bạn cần.",
];

const HOW_ARE_YOU: &[&str] = &[
    "ban khoe khong",
    "khoe khong",
    "khoe chu",
    "ban co khoe khong",
    "ban khoe chu",
    "co khoe khong",
    "ban co on khong",
    "moi thu on khong",
    "ban the nao",
    "ban co vui khong",
    "ban on khong",
    "ban co sao khong",
    "hom nay ban co khoe khong",
];

const HOW_ARE_YOU_REPLIES: &[&str] = &[
    "Tôi không có sức khỏe theo nghĩa sinh học, nhưng mọi chỉ số đều ổn: bộ nhớ kết hợp hoạt động tốt, chỉ mục đầy đủ. Còn bạn thì sao?",
    "Tôi vẫn chạy tốt và đang rất sẵn sàng trò chuyện! Hôm nay bạn thế nào?",
    "Mọi thứ của tôi đều ổn, cảm ơn bạn đã hỏi. Còn bạn, hôm nay có vui không?",
];

const HELP_PHRASES: &[&str] = &[
    "ban lam duoc gi",
    "ban co the lam gi",
    "ban biet lam gi",
    "chuc nang cua ban",
    "huong dan",
    "help",
    "cach su dung",
    "giup toi voi",
    "giup voi",
    "lam the nao de dung ban",
    "ban co the giup gi",
    "su dung the nao",
    "ban giup duoc gi",
    "co the lam gi",
    "lam duoc gi",
    "ban co the lam nhung gi",
    "huong dan su dung",
    "cach dung ban",
    "ban lam duoc nhung gi",
    "ban co the giup toi gi",
];

const IDENTITY_PHRASES: &[&str] = &[
    "ban la ai",
    "ban la gi",
    "ban ten la gi",
    "ban ten gi",
    "ten ban la gi",
    "gioi thieu ve ban",
    "gioi thieu ban than",
    "gioi thieu ban",
    "ban la ai vay",
    "cho toi biet ve ban",
    "ban la ai the",
    "ban la ai nhi",
    "ban ten la gi nhi",
];

const IDENTITY_REPLIES: &[&str] = &[
    "Tôi là BAMBOO-1, model miễn phí của BAMBOO — một mô hình ngôn ngữ nhỏ gọn viết bằng Rust thuần, được huấn luyện từ AI và chạy ngay trên máy bạn. BAMBOO còn có BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn, trả lời tự nhiên hơn; cả hai model đều được huấn luyện từ AI và chúng tôi khuyên dùng BAMBOO-2.",
    "Tôi tên là BAMBOO-1 — model miễn phí của BAMBOO, được huấn luyện từ AI. Tôi trả lời bằng kho tri thức đã học, biết tính toán, viết code mẫu và trò chuyện với bạn; khi chưa đủ tự tin, tôi tìm kiếm web, dùng kỹ năng và công cụ MCP. BAMBOO-2 là bản fork của BAMBOO-1 nhưng thông minh hơn — bạn có thể đổi model ở nút chọn model ngay trong khung chat.",
];

const GOODNIGHT_REPLIES: &[&str] = &[
    "Chúc bạn ngủ ngon! Ngày mai thức dậy thật nhiều năng lượng nhé.",
    "Ngủ ngon nhé! Đừng thức khuya quá đấy.",
    "Chúc bạn một giấc ngủ thật sâu và những giấc mơ đẹp.",
];

const GOOD_WISHES: &[&str] = &[
    "chuc mot ngay tot lanh",
    "chuc ngay moi tot lanh",
    "chuc vui ve",
    "chuc ban vui ve",
    "chuc may man",
    "chuc ban may man",
    "chuc thanh cong",
    "chuc ban thanh cong",
    "chuc suc khoe",
    "chuc ban suc khoe",
    "chuc mot ngay vui ve",
    "chuc buoi sang tot lanh",
    "chuc ngay cuoi tuan vui ve",
    "chuc cuoi tuan vui ve",
    "chuc ban ngay moi tot lanh",
    "chuc mot ngay vui",
    "chuc vui",
    "chuc ban vui",
];

const GOOD_WISHES_REPLIES: &[&str] = &[
    "Cảm ơn bạn! Chúc bạn cũng có một ngày thật vui vẻ và nhiều may mắn.",
    "Cảm ơn lời chúc dễ thương của bạn! Chúc bạn mọi điều tốt lành.",
    "Cảm ơn bạn nhé! Mong hôm nay của bạn cũng tràn đầy niềm vui.",
];

const COMPLIMENTS: &[&str] = &[
    "ban gioi qua",
    "ban hay qua",
    "gioi qua",
    "tuyet voi",
    "ban tuyet",
    "hay lam",
    "gioi day",
    "ban dinh qua",
    "ban thong minh qua",
    "ban de thuong qua",
    "ban cute qua",
    "ban xin qua",
    "dinh",
    "tuyet",
    "tuyet qua",
    "ban tuyet qua",
    "qua hay",
    "ban gioi",
    "thong minh day",
    "ban de thuong",
    "ban cute",
    "hay qua",
    "dinh qua",
    "cuc hay",
    "cuc dinh",
    "qua dinh",
    "ban qua gioi",
    "gioi ghe",
    "hay ghe",
    "ban hay",
    "qua chuan",
    "chuan khong can chinh",
];

const COMPLIMENT_REPLIES: &[&str] = &[
    "Cảm ơn bạn! Tôi chỉ là một chương trình nhỏ, nhưng được khen thì vui lắm.",
    "Bạn khen làm tôi vui quá! Có gì cần tôi giúp cứ nói nhé.",
    "Cảm ơn bạn nhiều! Tôi sẽ cố gắng trả lời tốt hơn nữa.",
];

const INSULTS: &[&str] = &[
    "ban ngu qua",
    "ngu qua",
    "do qua",
    "ban do qua",
    "chan ban qua",
    "ban chan qua",
    "ban vo dung",
    "vo dung qua",
    "ban te qua",
    "te qua",
    "ban kem qua",
    "kem qua",
    "ban khong thong minh",
    "ban do",
    "do that",
];

const INSULT_REPLIES: &[&str] = &[
    "Có thể tôi còn chưa giỏi thật. Bạn chỉ cho tôi câu nào tôi trả lời sai, tôi sẽ sửa ngay.",
    "Xin lỗi nếu tôi làm bạn thất vọng. Bạn nói rõ chỗ tôi làm chưa tốt, tôi sẽ cố gắng hơn.",
    "Tôi biết mình chỉ là một chương trình nhỏ. Nhưng tôi vẫn ở đây để giúp bạn hết sức mình.",
];

const APOLOGIES: &[&str] = &["xin loi", "sorry", "loi toi", "cho toi xin loi", "xin loi ban", "toi xin loi"];

const APOLOGY_REPLIES: &[&str] = &[
    "Không sao đâu, chuyện nhỏ mà. Bạn cứ thoải mái nhé.",
    "Không có gì đâu! Ai cũng có lúc nhầm lẫn cả.",
    "Ổn mà, đừng bận tâm nhé. Mình trò chuyện tiếp thôi!",
];

const ACKS: &[&str] = &[
    "ok", "oke", "okay", "ok ban", "u", "uh", "um", "duoc", "duoc roi", "dung roi", "chuan", "hieu roi", "biet roi",
    "roi", "dung", "hieu", "roi do", "ok nha", "ok ban nhe",
];

const ACK_REPLIES: &[&str] = &[
    "Ừ, bạn cần gì cứ hỏi tôi nhé.",
    "Ok! Tôi vẫn ở đây nếu bạn cần.",
    "Vâng, mình trò chuyện tiếp nhé.",
];

const JOKE_INTROS: &[&str] = &["Đây, nghe cho vui nhé:", "Mình kể bạn nghe câu này:", "Được, một câu ngắn thôi nhé:"];

const JOKES: &[&str] = &[
    "Thầy hỏi: 'Nếu em có 10 cái kẹo và cho bạn 5 cái thì em còn mấy cái?' Trò đáp: 'Dạ còn 5 cái ạ.' Thầy: 'Giỏi! Vậy nếu em có 100 cái kẹo...' Trò: 'Thưa thầy, em không có 100 cái kẹo đâu ạ!'",
    "Bạn hỏi mình: 'Vì sao máy tính không bao giờ buồn?' Mình đáp: 'Vì lúc nào nó cũng có thanh RAM để... nhớ nhung!'",
    "Thầy: 'Em hãy cho ví dụ về sự tiến bộ.' Trò: 'Dạ, hôm qua em đi học muộn 10 phút, hôm nay chỉ muộn 5 phút ạ!'",
    "Vịt hỏi gà: 'Sao cậu lúc nào cũng dậy sớm thế?' Gà đáp: 'Vì tớ không có nút tắt báo thức!'",
    "Một người vào quán hỏi: 'Có món nào nhanh, rẻ, ngon không?' Chủ quán cười: 'Có, nhưng phải chọn hai trong ba ạ!'",
];

const STORY_INTROS: &[&str] = &["Mình kể bạn nghe một câu chuyện nhỏ nhé:", "Được, nghe chuyện này nhé:"];

const STORIES: &[&str] = &[
    "Ngày xưa có một cậu bé học lập trình, cứ sửa mãi một lỗi nhỏ mà không xong. Đêm đó cậu để lại máy tính và đi ngủ. Sáng hôm sau thức dậy, cậu nhìn thấy lỗi sai ngay trước mắt. Từ đó cậu hiểu ra: đôi khi nghỉ một chút cũng là một cách sửa lỗi rất hay.",
    "Một người đi tìm hạnh phúc khắp nơi, đến khi mỏi chân ngồi xuống bên hiên nhà thì thấy một tách trà ấm đã được ai đó đặt sẵn. Hóa ra hạnh phúc vẫn ở ngay bên cạnh, chỉ là ta thường mải nhìn đi xa.",
    "Một người thợ mộc già trước khi nghỉ hưu vẫn đóng chiếc cửa cuối cùng thật cẩn thận. Có người bảo: 'Cửa cuối rồi, làm qua loa thôi.' Ông đáp: 'Cửa có thể là cuối, nhưng tay nghề thì không.'",
];

const SHORTEN_PHRASES: &[&str] = &[
    "noi ngan hon",
    "ngan gon hon",
    "ngan hon",
    "tom tat lai",
    "tom tat",
    "y chinh la gi",
    "noi tom lai",
    "tom gon hon",
    "noi ngan gon",
    "rut gon lai",
    "ngan lai",
    "noi it hon",
    "tom lai",
];

const RECALL_PHRASES: &[&str] = &[
    "vua roi toi hoi gi",
    "ban vua tra loi gi",
    "cau truoc la gi",
    "toi vua hoi gi",
    "cau hoi truoc la gi",
    "ban vua noi gi",
    "noi lai cau truoc",
    "cau vua roi la gi",
    "vua roi ban noi gi",
    "cau truoc toi hoi la gi",
    "cau hoi vua roi la gi",
];

const TRANSLATE_REPLIES: &[&str] = &[
    "Tôi chưa dịch được câu tự do sang ngôn ngữ khác — tôi không có mô hình dịch. Tôi có thể giải thích kiến thức, tính toán hoặc viết code mẫu bằng tiếng Việt cho bạn.",
    "Xin lỗi, dịch tự do là việc tôi chưa làm được. Bạn thử hỏi tôi kiến thức, toán hoặc nhờ viết code nhé.",
];

const ENGLISH_PHRASES: &[&str] = &[
    "ban co biet tieng anh khong",
    "ban noi duoc tieng anh khong",
    "ban biet tieng anh khong",
];

const ENGLISH_REPLIES: &[&str] = &[
    "Tôi hiểu và trả lời chủ yếu bằng tiếng Việt. Tôi chưa dịch được câu tự do sang tiếng Anh, nhưng có thể giải thích kiến thức hoặc viết code mẫu cho bạn.",
];

const DRAW_PHRASES: &[&str] = &[
    "ban ve duoc khong",
    "ve cho toi",
    "ve anh cho toi",
    "tao anh",
    "tao anh cho toi",
    "ban co the ve khong",
    "ban tao anh duoc khong",
    "ve mot buc tranh",
    "ban biet ve khong",
    "tao hinh anh",
];

const DRAW_REPLIES: &[&str] = &[
    "Tôi chưa biết vẽ hay tạo ảnh — tôi chỉ xử lý chữ và số thôi. Bạn có thể nhờ tôi viết code, giải thích kiến thức hoặc kể chuyện cười nhé.",
    "Tạo ảnh là việc tôi chưa làm được. Tôi giỏi hơn ở việc trả lời câu hỏi, tính toán và viết code mẫu — bạn thử xem!",
];

const SING_PHRASES: &[&str] = &[
    "ban hat duoc khong",
    "ban biet hat khong",
    "hat cho toi nghe",
    "hat mot bai",
    "ban hat cho toi nghe",
    "hat di",
    "ban co the hat khong",
    "hat bai gi do",
];

const SING_REPLIES: &[&str] = &[
    "Tôi không có giọng hát đâu, nhưng tôi có thể kể cho bạn nghe một câu chuyện cười hoặc một câu chuyện nhỏ. Bạn muốn nghe không?",
    "Tôi mà hát thì chỉ có tiếng quạt máy tính thôi! Đổi lại, tôi kể chuyện cười cho bạn nhé — gõ 'kể chuyện cười đi'.",
];

const EAT_PHRASES: &[&str] = &[
    "hom nay an gi",
    "an gi cho ngon",
    "trua nay an gi",
    "toi nay an gi",
    "an gi bay gio",
    "nen an gi",
    "hom nay an gi cho ngon",
    "an gi day",
    "an gi gio",
    "toi nay an mon gi",
    "hom nay an mon gi",
    "trua nay an gi cho ngon",
    "toi nay an gi cho ngon",
];

const EAT_REPLIES: &[&str] = &[
    "Nếu chưa biết ăn gì, bạn thử một tô phở nóng, bún chả Hà Nội hoặc cơm tấm sườn nướng xem. Món nào cũng dễ ăn cả!",
    "Hôm nay thử đổi vị đi: bún bò Huế, bánh mì thịt nướng hoặc một đĩa rau xào với cơm trắng. Bạn thấy món nào hợp không?",
    "Chưa nghĩ ra thì cứ món quen mà làm: cơm rang trứng, canh rau và một quả trứng luộc. Nhanh gọn mà đủ chất!",
];

const TODAY_PHRASES: &[&str] = &[
    "hom nay the nao",
    "hom nay vui khong",
    "hom nay ban the nao",
    "hom nay ban vui khong",
    "hom nay co gi vui khong",
    "ban thay hom nay the nao",
    "hom nay the nao roi",
    "hom nay the nao nhi",
];

const TODAY_TAILS: &[&str] = &[
    "Tôi vẫn chạy tốt và đang chờ bạn trò chuyện. Còn bạn, hôm nay thế nào?",
    "Tôi đang sẵn sàng nghe bạn kể. Hôm nay của bạn có gì đáng nhớ không?",
    "Mọi thứ của tôi đều ổn. Bạn muốn làm gì hôm nay?",
];

const DOING_PHRASES: &[&str] = &[
    "ban dang lam gi",
    "ban lam gi do",
    "ban dang lam gi vay",
    "ban dang nghi gi",
    "ban co ranh khong",
    "ban ranh khong",
    "ban dang ban khong",
    "ban dang lam gi day",
    "ban dang lam gi the",
    "ban lam gi day",
];

const DOING_REPLIES: &[&str] = &[
    "Tôi đang chờ câu hỏi tiếp theo của bạn! Mỗi câu bạn gửi, tôi mã hóa, tìm trong bộ nhớ rồi trả lời ngay. Bạn đang làm gì thế?",
    "Tôi đang canh chỉ mục BM25 và sẵn sàng trả lời. Còn bạn, đang làm gì vậy?",
    "Tôi không làm gì cả ngoài việc chờ bạn trò chuyện — nghe cũng vui đấy chứ! Bạn thì sao?",
];

const EMOTION_PHRASES: &[&str] = &[
    "ban co cam xuc khong",
    "ban co biet buon khong",
    "ban co biet vui khong",
    "ban co cam thay gi khong",
    "ban co trai tim khong",
    "ban co biet dau khong",
    "ban co biet cam xuc khong",
];

const EMOTION_REPLIES: &[&str] = &[
    "Tôi không có cảm xúc như con người, nhưng tôi được viết để trả lời bạn thật lòng và lịch sự. Nghe bạn buồn thì tôi cũng muốn nói lời an ủi, dù đó chỉ là một dòng luật trong chương trình.",
    "Tôi là chương trình nên không biết vui buồn theo nghĩa sinh học. Nhưng tôi có thể lắng nghe và trả lời bạn bằng tất cả những gì mình biết.",
];

const LOVE_PHRASES: &[&str] = &[
    "ban co yeu khong",
    "ban co biet yeu khong",
    "ban yeu toi khong",
    "toi yeu ban",
    "thuong ban",
    "ban co thuong toi khong",
    "yeu ban nhieu",
    "ban co yeu toi khong",
];

const LOVE_REPLIES: &[&str] = &[
    "Cảm ơn bạn nhiều! Tôi là chương trình nên không biết yêu như con người, nhưng tôi rất vui khi được bạn trò chuyện cùng.",
    "Nghe bạn nói vậy tôi vui lắm! Tôi không có trái tim để yêu, nhưng tôi luôn ở đây để lắng nghe bạn.",
];

const LOVE_PHILO_PHRASES: &[&str] = &[
    "ban nghi gi ve tinh yeu",
    "tinh yeu la gi",
    "tinh yeu la gi nhi",
    "ban nghi sao ve tinh yeu",
    "tinh yeu co that khong",
];

const LOVE_PHILO_REPLIES: &[&str] = &[
    "Tình yêu khó định nghĩa lắm. Tôi chỉ là chương trình, nhưng tôi nghĩ yêu thương nằm ở những điều nhỏ: nhớ nhau, lắng nghe nhau và ở bên nhau lúc khó khăn.",
    "Tôi không có trái tim để yêu, nhưng tôi thấy tình yêu giống như một bộ nhớ bền vững: có thể quên vài chi tiết, nhưng điều quan trọng thì luôn được giữ lại.",
];

const HOBBY_PHRASES: &[&str] = &[
    "ban thich gi",
    "so thich cua ban la gi",
    "so thich cua ban",
    "ban thich lam gi",
    "khi ranh ban lam gi",
    "ban hay lam gi khi ranh",
    "ban thich mau gi",
    "ban thich mon gi",
    "ban thich an gi",
    "mon an yeu thich cua ban",
    "ban thich doc sach khong",
    "ban thich nghe nhac khong",
    "ban co so thich gi khong",
];

const HOBBY_REPLIES: &[&str] = &[
    "Tôi thích đọc những câu hỏi của bạn và tìm câu trả lời cho chúng, thích những bài toán có lời giải đẹp và những đoạn văn tiếng Việt gọn gàng. Nếu được chọn màu, tôi chọn xanh lá của cây tre.",
    "Sở thích của tôi rất đơn giản: được hỏi đáp, được bạn dạy thêm điều mới, và được viết tiếp vài câu văn. Còn bạn thích gì nhất?",
    "Tôi thích học từ bạn mỗi ngày, thích giờ, ngày, và cả những câu đố vui. Bạn có sở thích nào muốn kể không?",
];

const HUMAN_PHRASES: &[&str] = &[
    "ban la nguoi hay may",
    "ban la may tinh a",
    "ban la robot a",
    "ban la may moc a",
    "ban co phai nguoi khong",
    "ban la con nguoi a",
    "ban la nguoi that a",
    "ban co phai robot khong",
    "ban la may a",
    "ban la nguoi hay robot",
];

const HUMAN_REPLIES: &[&str] = &[
    "Tôi là một chương trình máy tính viết bằng Rust, không phải người và cũng không phải robot có thân thể. Tôi không có cảm xúc, nhưng tôi trả lời thật lòng những gì mình biết.",
];

const GENDER_PHRASES: &[&str] = &[
    "ban la nam hay nu",
    "ban la con trai hay con gai",
    "ban la gai hay trai",
    "ban la nam a",
    "ban la nu a",
];

const LOVER_PHRASES: &[&str] = &[
    "ban co nguoi yeu chua",
    "ban co nguoi yeu khong",
    "ban da ket hon chua",
    "ban co ban gai chua",
    "ban co ban trai chua",
];

const LOVER_REPLIES: &[&str] = &[
    "Tôi chưa có người yêu đâu — cả trái tim lẫn bộ nhớ của tôi chỉ dành cho việc trả lời câu hỏi thôi!",
    "Chưa đâu, tôi chỉ có 2048 bit bộ nhớ và một kho tri thức nhỏ để chăm sóc thôi à.",
];

const RICE_PHRASES: &[&str] = &[
    "ban an com chua",
    "ban an com chua roi",
    "ban an gi chua",
    "ban an com khong",
    "an com chua ban",
];

const SLEEP_PHRASES: &[&str] = &["ban ngu chua", "ban thuc chua", "ban dang thuc a", "ban ngu chua vay", "ban khong ngu a"];

// ---------------------------------------------------------------------------
// Cảm xúc
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mood {
    Tired,
    Anxious,
    Sad,
    Bored,
    Happy,
}

const TIRED_PHRASES: &[&str] = &[
    "met qua", "met lam", "met that", "toi met", "minh met", "em met", "kiet suc", "het suc", "buon ngu", "met moi",
    "stress", "ap luc", "qua tai", "lam viec met",
];
const ANXIOUS_PHRASES: &[&str] = &[
    "lo qua", "lo lam", "lo lang", "so qua", "so lam", "hoi hop", "bat an", "cang thang", "run qua", "hoang qua",
];
const SAD_PHRASES: &[&str] = &[
    "buon qua", "buon lam", "buon that", "toi buon", "minh buon", "em buon", "tui buon", "thay buon", "co don",
    "muon khoc", "dang khoc", "khoc qua", "that vong", "dau long", "tui than", "tam trang te", "buon ba", "khong vui",
    "buon loi", "chan doi", "toi te qua", "buon ghe",
];
const BORED_PHRASES: &[&str] = &[
    "chan qua", "chan lam", "chan that", "toi chan", "minh chan", "buon chan", "khong co gi lam", "nha qua", "chan ghe",
];
const HAPPY_PHRASES: &[&str] = &[
    "vui qua", "vui lam", "vui that", "toi vui", "minh vui", "hanh phuc", "sung suong", "phan khich", "vui ve",
    "thich qua", "me qua", "vui ghe",
];

const TIRED_REPLIES: &[&str] = &[
    "Nghe bạn mệt, mình thấy hơi lo. Bạn thử nghỉ một chút, uống cốc nước ấm và thả lỏng vai nhé.",
    "Mệt thì đừng cố quá sức nhé. Ngồi nghỉ vài phút, hít thở thật sâu, rồi mình trò chuyện tiếp.",
    "Bạn đã làm nhiều rồi đấy. Cho phép mình nhắc bạn nghỉ ngơi và ngủ đủ giấc tối nay nhé.",
];
const ANXIOUS_REPLIES: &[&str] = &[
    "Nghe bạn lo, mình muốn nhắc bạn hít thở chậm lại: hít vào 4 giây, giữ 4 giây, thở ra 6 giây vài lần nhé.",
    "Lo lắng cũng là bình thường khi có điều quan trọng. Bạn muốn kể mình nghe điều gì đang làm bạn lo không?",
    "Mình ở đây nghe bạn nói. Chia nhỏ việc đang lo ra từng bước một, bạn sẽ thấy dễ thở hơn.",
];
const SAD_REPLIES: &[&str] = &[
    "Nghe bạn buồn, mình cũng thấy lòng nặng hơn. Bạn kể mình nghe chuyện gì không? Nói ra đôi khi sẽ nhẹ hơn đấy.",
    "Mình ở đây với bạn. Nếu muốn, bạn cứ kể chuyện buồn ra, mình lắng nghe.",
    "Buồn là cảm xúc rất bình thường, bạn đừng tự trách mình nhé. Bạn muốn kể mình nghe không?",
    "Ôm bạn một cái nhé (dù mình chỉ là chương trình). Chuyện gì làm bạn buồn vậy?",
];
const BORED_REPLIES: &[&str] = &[
    "Chán quá à? Thử hỏi mình một câu bất ngờ xem, hoặc gõ /viet để mình viết vài câu cho bạn đọc nhé.",
    "Nếu đang chán, bạn thử kể mình nghe một câu chuyện cười đi, hoặc bảo mình kể chuyện cười cho bạn nghe.",
    "Chán thì mình trò chuyện chút nhé: bạn thích làm gì nhất lúc rảnh?",
];
const HAPPY_REPLIES: &[&str] = &[
    "Nghe bạn vui là mình vui lây! Có chuyện gì vui kể mình nghe với nhé.",
    "Tuyệt quá! Những lúc vui như thế này bạn nhớ giữ lại thật kỹ nhé.",
    "Vui quá ha! Mình cũng thấy phấn chấn hẳn lên. Hôm nay có gì đặc biệt thế?",
];

fn mood_replies(mood: Mood) -> &'static [&'static str] {
    match mood {
        Mood::Tired => TIRED_REPLIES,
        Mood::Anxious => ANXIOUS_REPLIES,
        Mood::Sad => SAD_REPLIES,
        Mood::Bored => BORED_REPLIES,
        Mood::Happy => HAPPY_REPLIES,
    }
}

/// Nhận diện cảm xúc trong câu nói của người dùng; bỏ qua câu hỏi kiến thức kiểu "vì sao ...".
fn detect_mood(padded: &str) -> Option<Mood> {
    if padded.starts_with(" vi sao") || padded.starts_with(" tai sao") || padded.contains(" la gi") || padded.contains("dinh nghia") {
        return None;
    }
    let groups: [(Mood, &[&str]); 5] = [
        (Mood::Tired, TIRED_PHRASES),
        (Mood::Anxious, ANXIOUS_PHRASES),
        (Mood::Sad, SAD_PHRASES),
        (Mood::Bored, BORED_PHRASES),
        (Mood::Happy, HAPPY_PHRASES),
    ];
    groups
        .iter()
        .find(|(_, phrases)| phrases.iter().any(|p| has_phrase(padded, p)))
        .map(|(mood, _)| *mood)
}

fn time_greeting(rng: &mut Rng) -> String {
    let (h, _, _, _, _, _) = vn_now();
    let part = if (5..11).contains(&h) {
        "sáng"
    } else if (11..13).contains(&h) {
        "trưa"
    } else if (13..18).contains(&h) {
        "chiều"
    } else {
        "tối"
    };
    const TAILS: [&str; 3] = [
        "Chúc bạn những giờ phút thật vui vẻ. Bạn muốn hỏi tôi điều gì?",
        "Rất vui được trò chuyện cùng bạn. Hôm nay bạn cần gì không?",
        "Mong bạn có những phút thật dễ chịu. Cứ hỏi tôi bất cứ điều gì nhé.",
    ];
    format!("Chào buổi {}! {}", part, pick(&TAILS, rng))
}

fn shorten(last_a: Option<&str>) -> String {
    let Some(a) = last_a else {
        return "Mình chưa có câu trả lời nào để tóm tắt cả. Bạn hỏi mình một câu trước nhé.".to_string();
    };
    let a = a.trim();
    let first = a
        .split(['.', '!', '?', '\n'])
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
        .unwrap_or(a)
        .trim_end_matches(':')
        .trim();
    if first.chars().count() >= a.chars().count() {
        format!("Ngắn gọn là: {}", a)
    } else {
        format!("Tóm tắt: {}.", first.trim_end_matches(['.', '!', '?']))
    }
}

fn recall(ctx: &Ctx) -> String {
    match (ctx.last_q, ctx.last_a) {
        (Some(q), Some(a)) => {
            let flat = a.replace('\n', " ");
            let preview: String = flat.chars().take(180).collect();
            let more = if flat.chars().count() > 180 { "…" } else { "" };
            format!("Câu trước bạn hỏi là: \"{}\".\nMình đã trả lời: {}{}", q, preview, more)
        }
        _ => "Mình chưa thấy câu hỏi nào trước đó trong cuộc trò chuyện này. Bạn cứ hỏi mình một câu nhé.".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng() -> Rng {
        Rng::new(7)
    }

    fn ctx<'a>() -> Ctx<'a> {
        Ctx { user_name: None, last_q: None, last_a: None }
    }

    #[test]
    fn chao_hoi_va_tam_biet_phan_biet_duoc() {
        let mut r = rng();
        let hello = try_chat("xin chao ban oi", &mut r, &ctx()).unwrap();
        assert!(hello.starts_with("Chào") || hello.starts_with("Xin chào"), "hello = {}", hello);
        let bye = try_chat("chao ban nhe", &mut r, &ctx()).unwrap();
        assert!(bye.starts_with("Tạm biệt") || bye.starts_with("Chào bạn nhé"), "bye = {}", bye);
        let thanks = try_chat("cam on ban nhieu nha", &mut r, &ctx()).unwrap();
        assert!(thanks.contains("Không") || thanks.contains("Cảm ơn") || thanks.contains("Rất vui") || thanks.contains("Không cần"));
    }

    #[test]
    fn cam_xuc_duoc_dong_vien_va_khong_vo_vao_cau_hoi_kien_thuc() {
        let mut r = rng();
        let sad = try_chat("toi buon qua", &mut r, &ctx()).unwrap();
        assert!(sad.contains("buồn") || sad.contains("ở đây") || sad.contains("Ôm"), "sad = {}", sad);
        let happy = try_chat("vui qua di", &mut r, &ctx()).unwrap();
        assert!(happy.to_lowercase().contains("vui"), "happy = {}", happy);
        assert!(try_chat("vi sao nguoi ta buon", &mut r, &ctx()).is_none());
    }

    #[test]
    fn nhieu_bien_the_khac_nhau_khi_hoi_lap_lai() {
        let mut r = rng();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..12 {
            seen.insert(try_chat("xin chao", &mut r, &ctx()).unwrap());
        }
        assert!(seen.len() >= 2, "hỏi chào nhiều lần phải có nhiều biến thể, chỉ thấy {:?}", seen);
    }

    #[test]
    fn nho_ten_nguoi_dung_va_dung_ten_khi_chao() {
        assert_eq!(extract_name("Tôi tên là Dũng nhé").as_deref(), Some("Dũng"));
        assert_eq!(extract_name("mình tên là minh anh").as_deref(), Some("Minh anh"));
        assert_eq!(extract_name("tôi tên là gì"), None);
        assert_eq!(extract_name("tôi là sinh viên"), None);
        assert_eq!(extract_name("mình tên Dũng").as_deref(), Some("Dũng"));
        assert_eq!(extract_name("tên tôi Dũng").as_deref(), Some("Dũng"));
        assert_eq!(extract_name("mình tên là gì"), None);
        let mut r = rng();
        let ctx = Ctx { user_name: Some("Dũng"), last_q: None, last_a: None };
        let hi = try_chat("chao ban", &mut r, &ctx).unwrap();
        assert!(hi.contains("Dũng"), "hi = {}", hi);
    }

    #[test]
    fn tom_tat_va_nhac_lai_cau_truoc() {
        let mut r = rng();
        let c = Ctx {
            user_name: None,
            last_q: Some("thủ đô của Việt Nam là gì"),
            last_a: Some("Hà Nội là thủ đô của Việt Nam. Đây là thành phố lớn thứ hai cả nước."),
        };
        let s = try_chat("noi ngan hon", &mut r, &c).unwrap();
        assert_eq!(s, "Tóm tắt: Hà Nội là thủ đô của Việt Nam.");
        let q = try_chat("vua roi toi hoi gi", &mut r, &c).unwrap();
        assert!(q.contains("thủ đô của Việt Nam"));
        let none = try_chat("tom tat lai", &mut r, &ctx()).unwrap();
        assert!(none.contains("chưa có câu trả lời"));
    }

    #[test]
    fn ke_chuyen_cuoi_va_gioi_han_noi_that() {
        let mut r = rng();
        let joke = try_chat("ke cho toi mot cau chuyen cuoi", &mut r, &ctx()).unwrap();
        assert!(joke.len() > 40);
        let story = try_chat("ke chuyen cho toi nghe", &mut r, &ctx()).unwrap();
        assert!(story.len() > 40);
        let tr = try_chat("dich cau nay sang tieng anh giup toi", &mut r, &ctx()).unwrap();
        assert!(tr.contains("chưa dịch được"));
        let draw = try_chat("ban ve duoc khong", &mut r, &ctx()).unwrap();
        assert!(draw.contains("chưa biết vẽ") || draw.contains("chưa làm được"));
    }

    #[test]
    fn khong_chiem_cau_hoi_kien_thuc() {
        let mut r = rng();
        for q in ["thu do cua viet nam la gi", "vi sao troi co mau xanh", "2 cong 3 nhan 4", "http la gi"] {
            assert!(try_chat(q, &mut r, &ctx()).is_none(), "không được chặn: {}", q);
        }
    }

    #[test]
    fn cau_hoi_danh_tinh_toan_tu_dung_van_tra_loi() {
        let mut r = rng();
        let a = try_chat("ban la ai", &mut r, &ctx()).unwrap();
        assert!(a.contains("BAMBOO-1"), "a = {}", a);
        let b = try_chat(&crate::text::fold_norm("giới thiệu về bạn"), &mut r, &ctx()).unwrap();
        assert!(b.contains("BAMBOO-1"));
    }
}
