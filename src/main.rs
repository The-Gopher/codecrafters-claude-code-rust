use async_openai::types::chat::*;
use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::fs::File;
use std::io::Read;
use std::{env, process};
extern crate colored;
use colored::Colorize;

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

fn process_bash_command(arguments: &str) -> Result<String, Box<dyn std::error::Error>> {
    let args_json: Value = serde_json::from_str(arguments)?;
    let command = args_json["command"].as_str().unwrap_or("");
    let output = std::process::Command::new("sh")
        .arg("-c")
        .arg(command)
        .output()?;

    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    } else {
        eprintln!(
            "{}",
            format!(
                "Error executing command '{}': {}",
                command,
                String::from_utf8_lossy(&output.stderr)
            )
            .red()
        );
        Err("Command execution failed".into())
    }
}

fn process_read_function(arguments: &str) -> Result<String, Box<dyn std::error::Error>> {
    let args_json: Value = serde_json::from_str(arguments)?;
    let file_path = args_json["file_path"].as_str().unwrap_or("unknown");
    match File::open(file_path) {
        Ok(mut f) => {
            let mut contents = String::new();
            if let Err(e) = f.read_to_string(&mut contents) {
                eprintln!(
                    "{}",
                    format!("Error reading file {}: {}", file_path, e).red()
                );
                Err(Box::new(e))
            } else {
                Ok(contents)
            }
        }
        Err(e) => {
            eprintln!(
                "{}",
                format!("Error opening file {}: {}", file_path, e).red()
            );
            Err(Box::new(e))
        }
    }
}

fn process_write_function(arguments: &str) -> Result<String, Box<dyn std::error::Error>> {
    let args_json: Value = serde_json::from_str(arguments)?;
    let file_path = args_json["file_path"].as_str().unwrap_or("unknown");
    let content = args_json["content"].as_str().unwrap_or("");
    match std::fs::write(file_path, content) {
        Ok(_) => Ok(format!("Successfully wrote to file {}", file_path)),
        Err(e) => {
            eprintln!(
                "{}",
                format!("Error writing to file {}: {}", file_path, e).red()
            );
            Err(Box::new(e))
        }
    }
}

fn process_tool_calls(
    tool_calls: &[ChatCompletionMessageToolCalls],
) -> Vec<ChatCompletionRequestMessage> {
    tool_calls
        .iter()
        .map(|tool_call| match tool_call {
            ChatCompletionMessageToolCalls::Function(func_call) => {
                let func_name: String = func_call.function.name.clone();
                let func_arguments: String = func_call.function.arguments.to_string();

                let func_content: Result<String, Box<dyn std::error::Error>> =
                    match func_name.as_str() {
                        "Read" => process_read_function(&func_arguments),
                        "Write" => process_write_function(&func_arguments),
                        "Bash" => process_bash_command(&func_arguments),
                        _ => {
                            eprintln!(
                                "{}",
                                format!("Unknown function tool call: {}", func_call.function.name)
                                    .red()
                            );
                            Err("Unknown function tool call".into())
                        }
                    };

                func_content.map(|content| ChatCompletionRequestToolMessage {
                    content: ChatCompletionRequestToolMessageContent::Text(content),
                    tool_call_id: func_call.id.clone(),
                })
            }
            // Handle other tool types here if needed
            _ => {
                eprintln!("{}", "Unsupported tool call type".red());
                Err("Unsupported tool call type".into())
            }
        })
        .filter(|x| x.is_ok())
        .map(|x| ChatCompletionRequestMessage::Tool(x.unwrap()))
        .collect()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv::dotenv().ok();

    let args = Args::parse();

    let client = _get_client();

    let read_tool = ChatCompletionTools::Function(ChatCompletionTool {
        function: FunctionObject {
            name: "Read".to_owned(),
            description: Some("Read and return the contents of a file".to_string()),
            parameters: json!(
                {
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
            )
            .into(),
            strict: None,
        },
    });
    let write_tool = ChatCompletionTools::Function(ChatCompletionTool {
        function: FunctionObject {
            name: "Write".to_owned(),
            description: Some("Write content to a file".to_string()),
            parameters: json!({
              "type": "object",
              "required": [
                "file_path",
                "content"
              ],
              "properties": {
                "file_path": {
                  "type": "string",
                  "description": "The path of the file to write to"
                },
                "content": {
                  "type": "string",
                  "description": "The content to write to the file"
                }
              }
            })
            .into(),
            strict: None,
        },
    });
    let bash_tool = ChatCompletionTools::Function(ChatCompletionTool {
        function: FunctionObject {
            name: "Bash".to_owned(),
            description: Some("Execute a shell command".to_string()),
            parameters: json!({
              "type": "object",
              "required": ["command"],
              "properties": {
                "command": {
                  "type": "string",
                  "description": "The bash command to execute"
                }
              }
            })
            .into(),
            strict: None,
        },
    });
    let tools = vec![read_tool.clone(), write_tool.clone(), bash_tool.clone()];

    let user_message = ChatCompletionRequestUserMessage {
        content: ChatCompletionRequestUserMessageContent::Text(args.prompt.clone()),
        name: None,
    };

    let mut conversation: Vec<ChatCompletionRequestMessage> =
        vec![ChatCompletionRequestMessage::User(user_message)];

    for loop_idx in 1..100 {
        eprintln!(
            "Query {}: {}",
            loop_idx,
            serde_json::to_string(&conversation)
                .unwrap_or_else(|_| "Invalid JSON".to_string())
                .yellow()
        );
        let response = _query_assistant(&client, tools.clone(), conversation.clone()).await?;
        eprintln!(
            "Response {}: {}",
            loop_idx,
            format!("{}", serde_json::to_string(&response)?).magenta()
        );

        conversation.push(ChatCompletionRequestMessage::Assistant(
            ChatCompletionRequestAssistantMessage {
                tool_calls: response.message.tool_calls.clone(),
                content: response
                    .message
                    .content
                    .clone()
                    .map(|content| ChatCompletionRequestAssistantMessageContent::Text(content)),
                ..Default::default()
            },
        ));

        if response.message.tool_calls.is_some() {
            conversation.append(&mut process_tool_calls(
                response.message.tool_calls.as_ref().unwrap(),
            ));
        }

        if response
            .finish_reason
            .map(|reason| reason == FinishReason::Stop)
            .unwrap_or(false)
        {
            eprintln!(
                "{}",
                "Model finished with reason 'stop', ending conversation loop.".green()
            );
            let content = response
                .message
                .content
                .unwrap_or(" (no content)".to_string());
            println!("{}", content);
            // _print_conversation(&conversation);
            break;
        }
    }

    eprintln!(
        "Full Conversation: {}",
        serde_json::to_string(&conversation)?.yellow()
    );

    Ok(())
}

fn _get_client() -> Client<OpenAIConfig> {
    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("{}", "OPENROUTER_API_KEY is not set".red());
        process::exit(1);
    });

    Client::with_config(
        OpenAIConfig::new()
            .with_api_base(base_url)
            .with_api_key(api_key),
    )
}

async fn _query_assistant(
    client: &Client<OpenAIConfig>,
    tools: Vec<ChatCompletionTools>,
    conversation: Vec<ChatCompletionRequestMessage>,
) -> Result<ChatChoice, Box<dyn std::error::Error>> {
    let model = std::env::var("OPENROUTER_MODEL")
        .unwrap_or_else(|_| "anthropic/claude-haiku-4.5".to_string());

    let chat_request = CreateChatCompletionRequest {
        model: model.to_string(),
        messages: conversation.clone(),
        tools: Some(tools),

        ..Default::default()
    };

    let response = client.chat().create(chat_request).await?;

    Ok(response.choices[0].clone())
}

fn _print_conversation(conversation: &[ChatCompletionRequestMessage]) {
    eprintln!("{}", "Logs from your program will appear here!".red());

    conversation.iter().for_each(|message| match message {
        ChatCompletionRequestMessage::User(user_msg) => {
            eprintln!("User: ");
            match &user_msg.content {
                ChatCompletionRequestUserMessageContent::Text(content) => eprintln!(" {}", content),
                _ => eprintln!(" (no content)"),
            }
        }
        ChatCompletionRequestMessage::Assistant(assistant_msg) => {
            eprintln!(
                "Assistant: {}",
                serde_json::to_string(&assistant_msg)
                    .unwrap_or_else(|_| "Invalid JSON".to_string())
                    .blue()
            );
            match assistant_msg.content.as_ref() {
                Some(content) => match content {
                    ChatCompletionRequestAssistantMessageContent::Text(text) => {
                        eprintln!(" {}", text);
                        println!("{}", text)
                    }
                    ChatCompletionRequestAssistantMessageContent::Array(arr) => {
                        eprintln!(
                            " Unhandled: {}",
                            serde_json::to_string(arr)
                                .unwrap_or_else(|_| "Invalid JSON".to_string())
                        )
                    }
                },
                None => eprintln!(" (no content)"),
            }
        }
        _ => (),
    });
}
