//! The subset of Python's `re` the profile's dunder patterns are written in.
//!
//! `edge_rules.json` lists the double-underscore names the compiler emits as
//! regular expressions, which the Python gate matches with `re.match`. The crate
//! has no regex engine, so the patterns are read by this small one: literal
//! characters, `\d`, `\w`, parenthesized groups, the quantifiers `?`, `+` and
//! `*`, a leading `^` and a trailing `$`. `build.rs` compiles every pattern of
//! the data file with it, so a pattern outside the subset fails the build instead
//! of matching differently.
//!
//! The classes are ASCII, as the Python gate compiles the patterns (`re.ASCII`).

/// What one piece of a pattern matches once.
#[derive(Debug)]
enum Atom {
    Char(char),
    /// `\d`
    Digit,
    /// `\w`
    Word,
    Group(Vec<Piece>),
}

/// An atom with its repetition bounds.
#[derive(Debug)]
struct Piece {
    atom: Atom,
    min: usize,
    /// `None` for no upper bound
    max: Option<usize>,
}

/// A compiled pattern.
#[derive(Debug)]
pub struct Pattern {
    pieces: Vec<Piece>,
    /// Whether the pattern ends in `$`
    to_end: bool,
}

impl Pattern {
    /// Compile a pattern of the subset.
    ///
    /// :return: The pattern, or what in it lies outside the subset.
    pub fn compile(pattern: &str) -> Result<Pattern, String> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut at = usize::from(chars.first() == Some(&'^'));
        let mut end = chars.len();
        let to_end = end > at && chars[end - 1] == '$';
        if to_end {
            end -= 1;
        }
        let pieces = sequence(&chars[..end], &mut at)?;
        if at != end {
            return Err(format!("{pattern:?}: unbalanced `)` at {at}"));
        }
        Ok(Pattern { pieces, to_end })
    }

    /// Whether the pattern matches at the start of `text` (`re.match`).
    pub fn matches(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        sequence_matches(&self.pieces, &chars, 0, &|at| {
            !self.to_end || at == chars.len() || (at + 1 == chars.len() && chars[at] == '\n')
        })
    }
}

/// Read pieces up to the end of `chars` or a `)`, which is left unread.
fn sequence(chars: &[char], at: &mut usize) -> Result<Vec<Piece>, String> {
    let mut pieces = Vec::new();
    while *at < chars.len() {
        let atom = match chars[*at] {
            ')' => break,
            '(' => {
                *at += 1;
                let inner = sequence(chars, at)?;
                if chars.get(*at) != Some(&')') {
                    return Err("an unclosed group".to_string());
                }
                Atom::Group(inner)
            }
            '\\' => match chars.get(*at + 1) {
                Some('d') => {
                    *at += 1;
                    Atom::Digit
                }
                Some('w') => {
                    *at += 1;
                    Atom::Word
                }
                other => return Err(format!("the escape \\{other:?}")),
            },
            special @ ('.' | '[' | ']' | '{' | '}' | '|' | '?' | '+' | '*' | '^' | '$') => {
                return Err(format!("`{special}` where an atom stands"));
            }
            literal => Atom::Char(literal),
        };
        *at += 1;
        let (min, max) = match chars.get(*at) {
            Some('?') => (0, Some(1)),
            Some('+') => (1, None),
            Some('*') => (0, None),
            _ => (1, Some(1)),
        };
        if max != Some(1) || min != 1 {
            *at += 1;
            if matches!(chars.get(*at), Some('?' | '+' | '*' | '{')) {
                return Err("a stacked or counted quantifier".to_string());
            }
        } else if chars.get(*at) == Some(&'{') {
            return Err("a counted quantifier".to_string());
        }
        pieces.push(Piece { atom, min, max });
    }
    Ok(pieces)
}

/// Whether `pieces` match from `at` on with `rest` accepting where they end;
/// greedy with backtracking, as `re` matches.
fn sequence_matches(
    pieces: &[Piece],
    chars: &[char],
    at: usize,
    rest: &dyn Fn(usize) -> bool,
) -> bool {
    match pieces.split_first() {
        None => rest(at),
        Some((first, others)) => {
            repeat_matches(first, 0, chars, at, &|end| sequence_matches(others, chars, end, rest))
        }
    }
}

fn repeat_matches(
    piece: &Piece,
    count: usize,
    chars: &[char],
    at: usize,
    rest: &dyn Fn(usize) -> bool,
) -> bool {
    if piece.max.is_none_or(|max| count < max)
        && atom_matches(&piece.atom, chars, at, &|end| {
            end != at && repeat_matches(piece, count + 1, chars, end, rest)
        })
    {
        return true;
    }
    count >= piece.min && rest(at)
}

fn atom_matches(atom: &Atom, chars: &[char], at: usize, rest: &dyn Fn(usize) -> bool) -> bool {
    let next = chars.get(at).copied();
    match atom {
        Atom::Char(expected) => next == Some(*expected) && rest(at + 1),
        Atom::Digit => next.is_some_and(|c| c.is_ascii_digit()) && rest(at + 1),
        Atom::Word => next.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') && rest(at + 1),
        Atom::Group(pieces) => sequence_matches(pieces, chars, at, rest),
    }
}

#[cfg(test)]
mod tests {
    use super::Pattern;

    fn matches(pattern: &str, text: &str) -> bool {
        Pattern::compile(pattern).unwrap().matches(text)
    }

    #[test]
    fn the_profile_patterns() {
        assert!(matches(r"^__block_result(_\d+)?__$", "__block_result__"));
        assert!(matches(r"^__block_result(_\d+)?__$", "__block_result_12__"));
        assert!(!matches(r"^__block_result(_\d+)?__$", "__block_result_x__"));
        assert!(matches(r"^__loop_\d+__+$", "__loop_2___"));
        assert!(!matches(r"^__loop_\d+__+$", "__loop_2_"));
        assert!(matches(r"^__hist_\w+__$", "__hist_atr___"));
        assert!(matches(r"^__hist_\w+__$", "__hist_hl2_x__"));
        assert!(!matches(r"^__hist_\w+__$", "__hist__"));
        assert!(matches(r"^__switch(_\d+)?__$", "__switch__"));
        assert!(!matches(r"^__switch(_\d+)?__$", "__switch_x__"));
        // Without `$` the match is a prefix match, as `re.match` is
        assert!(matches(r"^__a", "__abc"));
    }

    #[test]
    fn outside_the_subset() {
        for pattern in [r"^[a]$", r"^a{2}$", r"^a|b$", r"^.$", r"^\s$", r"^(a$", r"^a)$", r"^a+?$"]
        {
            assert!(Pattern::compile(pattern).is_err(), "{pattern}");
        }
    }
}
