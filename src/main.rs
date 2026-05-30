use async_openai::Chat;
use async_openai::types::chat::{
    ChatChoice, ChatCompletionMessageToolCall, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessage, ChatCompletionRequestMessage,
    ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent, ChatCompletionTool,
    ChatCompletionTools, CreateChatCompletionRequest, FunctionObject,
};
use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::fs::File;
use std::io::Read;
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

fn handle_function_tool_call(tool_call: &ChatCompletionMessageToolCall) {
    let arguments = tool_call.function.arguments.as_str();
    if tool_call.function.name == "Read" {
        let args_json: Value = serde_json::from_str(arguments).unwrap_or(json!({}));
        handle_read_function_call(&args_json);
    } else {
        eprintln!("Unknown function tool call: {}", tool_call.function.name);
    }
}

fn handle_tool_call(tool_call: &ChatCompletionMessageToolCalls) {
    match tool_call {
        ChatCompletionMessageToolCalls::Function(func_call) => handle_function_tool_call(func_call),
        // Handle other tool types here if needed
        _ => eprintln!("Unsupported tool call type"),
    }
}

fn handle_choice(choice: &ChatChoice) {
    match &choice.message.content {
        Some(content) => println!("{}", content),
        None => eprintln!("No content in choice"),
    }
    match &choice.message.tool_calls {
        Some(tool_calls) => tool_calls.iter().for_each(handle_tool_call),
        None => eprintln!("No tool calls in choice"),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenv::dotenv().ok();

    let args = Args::parse();

    let client = _get_client();

    let user_message = ChatCompletionRequestUserMessage {
        content: ChatCompletionRequestUserMessageContent::Text(args.prompt.clone()),
        name: None,
    };

    let conversation: Vec<ChatCompletionRequestMessage> =
        vec![ChatCompletionRequestMessage::User(user_message)];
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

    let response = _query_assistant(&client, vec![read_tool], conversation.clone()).await?;
    eprintln!("{}", serde_json::to_string(&response)?);

    let conversation2 = conversation
        .clone()
        .push(ChatCompletionRequestMessage::Assistant(
            ChatCompletionRequestAssistantMessage {
                tool_calls: response.message.tool_calls.clone(),
                ..Default::default()
            },
        ));
    eprintln!("{}", serde_json::to_string(&conversation2)?);

    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    handle_choice(&response);

    // TODO: Uncomment the lines below to pass the first stage
    if let Some(content) = response.message.content.as_ref() {
        println!("{}", content);
    }

    Ok(())
}

fn _get_client() -> Client<OpenAIConfig> {
    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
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
    let is_local = std::env::var("IS_LOCAL")
        .map(|local| local == "true")
        .unwrap_or(false);

    let model = if is_local {
        "z-ai/glm-4.5-air:free"
    } else {
        "anthropic/claude-haiku-4.5"
    };

    let chat_request = CreateChatCompletionRequest {
        model: model.to_string(),
        messages: conversation.clone(),
        tools: Some(tools),

        ..Default::default()
    };

    let response = client.chat().create(chat_request).await?;

    Ok(response.choices[0].clone())
}
