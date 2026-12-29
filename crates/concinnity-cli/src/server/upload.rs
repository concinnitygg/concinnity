//! The page's uploads, one file per `POST /upload`: its body is the file, and
//! headers name the project, the file and whether it may replace one of the
//! same name.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use serde_json::{Value, json};

use crate::http::{Head, decode_field, write_head};
use concinnity_api::console::settings::LiveSettings;
use concinnity_api::host::projects::Projects;
use concinnity_api::upload::{Cause, Known, Refused, Upload};

/// The path the page uploads a file at.
pub(super) const UPLOAD_PATH: &str = "/upload";

// The header that names the project folder.
const FOLDER_HEADER: &str = "concinnity-folder";

// The header that names the file.
const FILE_HEADER: &str = "concinnity-file";

// The header that lets the file replace one of the same name.
const REPLACE_HEADER: &str = "concinnity-replace";

// What answers an upload that was not taken.
struct Refusal {
    status: u16,
    why: String,
    // Whether a file of that name is there, which a replace would overwrite.
    clash: bool,
}

impl Refusal {
    fn new(status: u16, why: impl Into<String>) -> Self {
        Self {
            status,
            why: why.into(),
            clash: false,
        }
    }
}

impl From<Refused> for Refusal {
    fn from(refused: Refused) -> Self {
        let status = match refused.cause {
            Cause::Name | Cause::Cut => 400,
            Cause::Folder => 403,
            Cause::Clash => 409,
            Cause::Size => 413,
            Cause::Unfit => 422,
            Cause::Unwritten => 500,
        };
        Self {
            clash: refused.cause == Cause::Clash,
            ..Self::new(status, refused.why)
        }
    }
}

// The upload `head` asks for, to one of `projects`.
fn asked(head: &Head, projects: &Projects) -> Result<Upload, Refusal> {
    let field = |name: &str| {
        head.header(name)
            .and_then(decode_field)
            .ok_or_else(|| Refusal::new(400, format!("the {name} header is missing")))
    };
    let folder = Known::of(projects, PathBuf::from(field(FOLDER_HEADER)?))?;
    let place = folder.file(&field(FILE_HEADER)?)?;
    let length = match head.header("content-length").map(str::parse::<u64>) {
        Some(Ok(length)) => length,
        Some(Err(_)) => return Err(Refusal::new(400, "the Content-Length is not a number")),
        None => return Err(Refusal::new(411, "an upload needs a Content-Length")),
    };
    let replace = head.header(REPLACE_HEADER) == Some("1");
    Ok(Upload::new(place, replace, length)?)
}

/// Answer the upload `head` opened, whose body is still on `input`. `busy`
/// says why no upload may land now, such as a prompt's run. `settings` say
/// whether an application it starts is given a `.gitignore`.
pub(super) fn serve<R: BufRead, W: Write>(
    head: &Head,
    projects: &Projects,
    busy: Option<&str>,
    settings: &LiveSettings,
    input: &mut R,
    output: &mut W,
) -> io::Result<()> {
    if head.method != "POST" {
        return write_json(output, 405, &json!({ "error": "an upload takes a POST" }));
    }
    let received = match busy {
        Some(why) => Err(Refusal::new(409, why)),
        None => asked(head, projects).and_then(|upload| Ok(upload.save(settings, input)?)),
    };
    match received {
        Ok(report) => write_json(output, 200, &json!({ "report": report })),
        Err(refusal) => write_json(
            output,
            refusal.status,
            &json!({ "error": refusal.why, "clash": refusal.clash }),
        ),
    }
}

fn write_json<W: Write>(output: &mut W, status: u16, body: &Value) -> io::Result<()> {
    let text = body.to_string();
    write_head(
        output,
        status,
        "Content-Type: application/json\r\n",
        text.len(),
    )?;
    output.write_all(text.as_bytes())?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Cursor;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::http::{encode_field, read_head};
    use concinnity_api::host::projects::Grant;
    use concinnity_api::settings::ToolSettings;

    // The status and the answer to an upload with the header lines `fields` and
    // `body`.
    fn post(
        projects: &Projects,
        busy: Option<&str>,
        fields: &[String],
        body: &str,
    ) -> (u16, Value) {
        let request = format!(
            "POST {UPLOAD_PATH} HTTP/1.1\r\nHost: x\r\n{}\r\n\r\n{body}",
            fields.join("\r\n")
        );
        let mut input = Cursor::new(request.into_bytes());
        let head = read_head(&mut input).unwrap().unwrap();
        let settings = LiveSettings::new(ToolSettings::default(), None);
        let mut output = Vec::new();
        serve(&head, projects, busy, &settings, &mut input, &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        (
            head[9..12].parse().unwrap(),
            serde_json::from_str(body).unwrap(),
        )
    }

    #[test]
    fn the_headers_name_the_file_and_the_answer_says_what_came_of_it() {
        crate::test_support::keep_out_of_home();
        let tree = TempTree::new();
        tree.write("my lamp/app.jsonl", "[\"AppConfig\",{\"name\":\"lamp\"}]\n");
        let projects = Projects::default();
        projects.add(&tree.join("my lamp"), Grant::Client).unwrap();
        let folder = encode_field(&tree.join("my lamp").to_string_lossy());
        let folder = format!("{FOLDER_HEADER}: {folder}");
        let file = format!("{FILE_HEADER}: {}", encode_field("intro note.txt"));
        let length = |body: &str| format!("Content-Length: {}", body.len());
        let whole = [folder.clone(), file.clone(), length("Hi\n")];

        let (status, answer) = post(&projects, None, &whole, "Hi\n");
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer["report"][0], "Added TextLabel 'intro note'");
        let (status, answer) = post(&projects, None, &whole, "Hi\n");
        assert_eq!((status, &answer["clash"]), (409, &json!(true)));
        let mut replacing = whole.to_vec();
        replacing.push(format!("{REPLACE_HEADER}: 1"));
        assert_eq!(post(&projects, None, &replacing, "Yo\n").0, 200);
        let landed = tree.join("my lamp/assets/intro note.txt");
        assert_eq!(fs::read_to_string(landed).unwrap(), "Yo\n");

        let (status, answer) = post(&projects, Some("a prompt is running"), &whole, "Hi\n");
        assert_eq!((status, &answer["clash"]), (409, &json!(false)));
        let bare = [length("")];
        assert_eq!(
            post(&projects, Some("a prompt is running"), &bare, "").0,
            409
        );
        let cut = [
            folder.clone(),
            format!("{FILE_HEADER}: cut.txt"),
            length("Hi\n"),
        ];
        assert_eq!(post(&projects, None, &cut, "H").0, 400);
        let elsewhere = format!("{FOLDER_HEADER}: /nowhere");
        for (fields, refused) in [
            (vec![folder.clone(), length("")], 400),
            (vec![folder.clone(), file.clone()], 411),
            (
                vec![folder.clone(), format!("{FILE_HEADER}: ../up.txt")],
                400,
            ),
            (vec![elsewhere.clone(), file.clone(), length("")], 403),
            (vec![elsewhere], 403),
            (
                vec![folder, file, format!("Content-Length: {}", u64::MAX)],
                413,
            ),
        ] {
            assert_eq!(post(&projects, None, &fields, "").0, refused, "{fields:?}");
        }
    }
}
