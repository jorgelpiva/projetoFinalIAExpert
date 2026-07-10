# Geração de Dígitos MNIST com C-VAE no Amazon SageMaker

Projeto final do Bootcamp **Cientista de Dados IA Expert — XP Educação**.

O projeto implementa, treina e publica um modelo generativo do tipo **Conditional Variational Autoencoder (C-VAE)** para criar imagens sintéticas de dígitos manuscritos do dataset MNIST. Todo o pipeline foi executado na AWS, utilizando Amazon S3 para armazenamento e Amazon SageMaker para treinamento e inferência.

## Objetivo

Construir um pipeline de Machine Learning em nuvem capaz de:

- Baixar e armazenar o dataset MNIST no Amazon S3;
- Treinar uma C-VAE em PyTorch no Amazon SageMaker;
- Salvar apenas o decoder do modelo treinado;
- Implantar o modelo em um endpoint gerenciado;
- Gerar imagens sintéticas condicionadas a um dígito informado de `0` a `9`.

## Visão geral da solução

```text
MNIST (torchvision)
        │
        ▼
Amazon S3
        │
        ▼
Job de treinamento no SageMaker
        │
        ▼
C-VAE em PyTorch
        │
        ▼
Artefato do decoder (decoder.pth)
        │
        ▼
Endpoint SageMaker
        │
        ▼
Imagem sintética do dígito solicitado
```

## Estrutura do repositório

| Arquivo | Descrição |
|---|---|
| `01_PrimeirosPassos.ipynb` | Notebook principal: preparação dos dados, envio ao S3, treinamento, deploy e testes de inferência. |
| `training_script.py` | Implementação e treinamento da C-VAE. |
| `inference.py` | Carregamento do decoder e geração de imagens no endpoint. |
| `RelatórioIAExpertJorgePiva.pdf` | Relatório completo do desafio, incluindo ambiente AWS, decisões técnicas, desafios e resultados. |

## Dataset

Foi utilizado o [MNIST](http://yann.lecun.com/exdb/mnist/), conjunto clássico de visão computacional com imagens em escala de cinza de dígitos manuscritos de `28 × 28` pixels.

Os dados são baixados com `torchvision.datasets.MNIST` e enviados a um bucket Amazon S3. Essa separação entre computação e armazenamento facilita a reprodução do treinamento e segue práticas comuns de pipelines em nuvem.

## Modelo: Conditional VAE

A C-VAE é uma variação da Variational Autoencoder que recebe, além da imagem, a classe desejada. Isso permite controlar qual dígito será gerado.

### Componentes

- **Encoder condicional:** recebe imagem e representação one-hot do dígito, produzindo `μ` e `log(σ²)` do espaço latente.
- **Reparametrização:** permite a amostragem do vetor latente durante o treinamento.
- **Decoder condicional:** recebe o vetor latente e o rótulo desejado para gerar uma imagem de `28 × 28`.
- **Função de perda:** combinação entre erro de reconstrução binário e divergência KL.

```text
Loss = Binary Cross Entropy + KL Divergence
```

A dimensão padrão do espaço latente é `120`.

## Treinamento

O treinamento é disparado pelo SageMaker utilizando:

| Parâmetro | Valor |
|---|---:|
| Framework | PyTorch 2.0 |
| Python | 3.10 |
| Instância | `ml.m5.large` |
| Épocas | 10 |
| Batch size | 64 |
| Dimensão latente | 120 |
| Learning rate | 0.001 |
| Classes | 10 |

A perda média por amostra diminuiu de **154,2604** na primeira época para **95,9711** na décima época, evidenciando o aprendizado das representações latentes.

## Inferência

Após o treinamento, somente o **decoder** é salvo como artefato final (`decoder.pth`).

Essa decisão reduz a complexidade do endpoint, já que o encoder é necessário apenas na etapa de treinamento. Na inferência, o endpoint recebe um rótulo, gera um vetor latente aleatório e produz uma imagem correspondente à classe solicitada.

Exemplo de payload:

```json
{
  "label": 7
}
```

A resposta contém uma matriz que pode ser convertida para uma imagem de `28 × 28`.

## Resultados

O endpoint foi publicado com sucesso no Amazon SageMaker e validado com a geração de imagens para os dígitos **7** e **5**.

O relatório observa melhor qualidade visual para alguns dígitos — especialmente o `7`. Para melhorar a geração em todas as classes, recomenda-se:

- aumentar o número de épocas;
- testar outras dimensões para o espaço latente;
- ajustar taxa de aprendizado e arquitetura;
- avaliar métricas adicionais de qualidade de imagens geradas.

## Desafios e soluções

| Desafio | Solução adotada |
|---|---|
| Timeout na primeira inferência (*cold start*) | Simplificação do modelo carregado no endpoint. |
| Erro de incompatibilidade entre pesos e arquitetura | Separação clara entre treinamento e inferência, salvando apenas o decoder. |
| Falhas de comunicação com o endpoint | Configuração explícita de serializador e desserializador JSON no `Predictor`. |

## Como executar

### Pré-requisitos

- Conta AWS com permissões para Amazon S3 e Amazon SageMaker;
- Ambiente Amazon SageMaker Studio/JupyterLab;
- Python 3.10;
- PyTorch, Torchvision, Boto3 e SageMaker SDK.

### Pipeline

1. Abra `01_PrimeirosPassos.ipynb` no SageMaker Studio.
2. Configure um bucket S3 e a IAM Role de execução.
3. Execute as células para baixar o MNIST e enviá-lo ao S3.
4. Execute o job de treinamento que utiliza `training_script.py`.
5. Publique o modelo utilizando `inference.py`.
6. Envie uma requisição com o rótulo desejado.
7. Visualize a matriz retornada como imagem `28 × 28`.

## Controle de custos

> Atenção: recursos da AWS podem gerar cobranças enquanto estiverem ativos.

Após os testes, remova os recursos provisionados:

- Endpoint e configuração do endpoint;
- Jobs e artefatos de treinamento não utilizados;
- Aplicações e espaços do SageMaker;
- Domínio, usuários e buckets S3, se não forem mais necessários.

O notebook já inclui a remoção do endpoint com:

```python
predictor.delete_endpoint()
```

## Autor

**Jorge Leandro Piva**  
Bootcamp Cientista de Dados IA Expert — XP Educação
