use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::fs::File;
use std::io::{Read};
use std::{env, process};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

fn handle_read_function_call(arguments: &Value) {
    let file_path = arguments["file_path"].as_str().unwrap_or("unknown");
    match File::open(file_path) {
        Ok(mut f) => {
            let mut contents = String::new();
            if let Err(e) = f.read_to_string(&mut contents) {
                eprintln!("Error reading file {}: {}", file_path, e);
            } else {
                println!("{}", contents);
            }
        }
        Err(e) => {
            eprintln!("Error opening file {}: {}", file_path, e);
        }
    }
}

fn handle_function_tool_call(tool_call: &Value) {
    let name = tool_call["function"]["name"].as_str().unwrap_or("unknown");
    let arguments = tool_call["function"]["arguments"].as_str().unwrap_or("{}");
    if name == "Read" {
        let args_json: Value = serde_json::from_str(arguments).unwrap_or(json!({}));
        handle_read_function_call(&args_json);
    } else {
        eprintln!("Unknown function tool call: {}", name);
    }
}

fn handle_tool_call(tool_call: &Value) {
    if tool_call["type"] == "function" {
        handle_function_tool_call(tool_call);
    }
}

fn handle_choice(choice: &Value) {
    choice["message"]["tool_calls"]
        .as_array()
        .unwrap_or(&vec![])
        .iter()
        .for_each(handle_tool_call);
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv::dotenv().ok();

    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let is_local = std::env::var("IS_LOCAL")
        .map(|local| local == "true")
        .unwrap_or(false);
    let model = if is_local {
        "z-ai/glm-4.5-air:free"
    } else {
        "anthropic/claude-haiku-4.5"
    };

    let client = Client::with_config(config);

    #[allow(unused_variables)]
    let response: Value = client
        .chat()
        .create_byot(json!(
        {
          "messages": [
            {
              "role": "user",
              "content": args.prompt
            }
          ],
          "tools": [
            {
              "type": "function",
              "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                  "type": "object",
                  "properties": {
                    "file_path": {
                      "type": "string",
                      "description": "The path to the file to read"
                    }
                  },
                  "required": [
                    "file_path"
                  ]
                }
              }
            }
          ],
          "model": model,
        }
        ))
        .await?;

    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    response["choices"]
        .as_array()
        .unwrap_or(&vec![])
        .iter()
        .for_each(handle_choice);

    // TODO: Uncomment the lines below to pass the first stage
    if let Some(content) = response["choices"][0]["message"]["content"].as_str() {
        println!("{}", content);
    }

    Ok(())
}
