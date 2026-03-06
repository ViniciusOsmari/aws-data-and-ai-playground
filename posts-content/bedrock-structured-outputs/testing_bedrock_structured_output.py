import boto3
import json

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")

# Definição do Schema para extração de metadados de filmes
movie_schema = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": "Título do filme"
        },
        "year": {
            "type": "integer",
            "description": "Ano de lançamento"
        },
        "director": {
            "type": "string",
            "description": "Nome do diretor"
        },
        "genres": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Lista de gêneros do filme"
        },
        "rating": {
            "type": "number",
            "minimum": 0,
            "maximum": 10,
            "description": "Nota do filme"
        },
        "cast": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Elenco principal"
        }
    },
    "required": ["title", "year", "director", "genres"],
    "additionalProperties": False
}

# Texto não estruturado sobre um filme
unstructured_text = """
O filme Inception, dirigido por Christopher Nolan em 2010, é um thriller de ficção científica 
que recebeu nota 8.8. O elenco principal inclui Leonardo DiCaprio, Marion Cotillard e Tom Hardy.
"""

# Extração via Converse API
response_converse = bedrock_client.converse(
    modelId="mistral.voxtral-mini-3b-2507",
    messages=[{"role": "user", "content": [{"text": f"Extraia as informações do filme: {unstructured_text}"}]}],
    inferenceConfig={"maxTokens": 1024},
    outputConfig={
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": json.dumps(movie_schema),
                    "name": "movie_extractor",
                    "description": "Extrai metadados estruturados de filmes"
                }
            }
        }
    }
)

result_converse = json.loads(response_converse["output"]["message"]["content"][0]["text"])

print("=== Resultado Converse API ===")
print(json.dumps(result_converse, indent=2, ensure_ascii=False))

# Extração via InvokeModel API
body = json.dumps({
    "messages": [
        {
            "role": "user",
            "content": f"Extraia as informações do filme: {unstructured_text}"
        }
    ],
    "inferenceConfig": {
        "maxTokens": 1024,
        "temperature": 0.0
    },
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "movie_extractor",
            "schema": movie_schema
        }
    }
})

response_invoke_model = bedrock_client.invoke_model(
    modelId="mistral.voxtral-mini-3b-2507",
    body=body,
    contentType="application/json",
    accept="application/json"
)

response_invoke_model = json.loads(response_invoke_model['body'].read())

result_invoke_model = json.loads(response_invoke_model["choices"][0]["message"]["content"])

print("\n=== Resultado InvokeModel API ===")
print(json.dumps(result_invoke_model, indent=2, ensure_ascii=False))