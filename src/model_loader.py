import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_model_quantized(use_flash_attention: bool = False):
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated() / (1024 ** 2)

    bnb_config = get_bnb_config()

    kwargs = {
        "quantization_config": bnb_config,
        "device_map": "auto",
        "torch_dtype": torch.float16,
    }

    if use_flash_attention:
        kwargs["attn_implementation"] = "flash_attention_2"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)

    mem_after = torch.cuda.memory_allocated() / (1024 ** 2)
    vram_used = mem_after - mem_before

    print(f"VRAM utilizada após carregamento quantizado: {vram_used:.2f} MB")
    return model, tokenizer, vram_used


def generate_synthetic_medical_context(target_tokens: int = 12000) -> str:
    chapters = [
        "Capítulo 1: Fisiologia Cardiovascular. O coração é um órgão muscular responsável pelo bombeamento do sangue por todo o organismo. "
        "A frequência cardíaca normal em adultos varia entre 60 e 100 batimentos por minuto. "
        "A pressão arterial sistólica representa a pressão durante a contração ventricular, enquanto a diastólica ocorre durante o relaxamento. "
        "A insuficiência cardíaca congestiva é caracterizada pela incapacidade do coração de suprir as demandas metabólicas do organismo. "
        "O infarto agudo do miocárdio ocorre pela obstrução de artérias coronárias, geralmente por placas ateroscleróticas. ",

        "Capítulo 2: Farmacologia Clínica. Os betabloqueadores reduzem a frequência cardíaca e a pressão arterial por antagonismo dos receptores adrenérgicos beta. "
        "Os inibidores da ECA bloqueiam a conversão de angiotensina I em angiotensina II, sendo utilizados no tratamento da hipertensão e insuficiência cardíaca. "
        "Os anticoagulantes orais como a varfarina requerem monitorização periódica do INR para prevenção de eventos tromboembólicos. "
        "A digoxina aumenta a contratilidade miocárdica e reduz a condução no nó atrioventricular. "
        "Os diuréticos de alça como a furosemida promovem natriurese e são utilizados em edemas de diversas etiologias. ",

        "Capítulo 3: Pneumologia. A asma brônquica é uma doença inflamatória crônica das vias aéreas caracterizada por hiper-responsividade brônquica. "
        "A DPOC engloba enfisema e bronquite crônica, sendo o tabagismo o principal fator de risco. "
        "A pneumonia bacteriana cursa com febre, tosse produtiva, dispneia e consolidações ao exame radiológico. "
        "O tromboembolismo pulmonar representa emergência médica com elevada mortalidade quando não tratado. "
        "A espirometria é o exame padrão ouro para diagnóstico e estadiamento das doenças obstrutivas pulmonares. ",

        "Capítulo 4: Neurologia. O acidente vascular cerebral isquêmico ocorre pela obstrução do fluxo sanguíneo cerebral. "
        "A janela terapêutica para trombólise com alteplase é de até 4,5 horas do início dos sintomas. "
        "A epilepsia é caracterizada por crises convulsivas recorrentes decorrentes de descargas elétricas anormais. "
        "A doença de Parkinson resulta da degeneração de neurônios dopaminérgicos na substância negra mesencefálica. "
        "A esclerose múltipla é doença desmielinizante autoimune que afeta o sistema nervoso central. ",

        "Capítulo 5: Endocrinologia. O diabetes mellitus tipo 2 resulta de resistência periférica à insulina combinada à disfunção das células beta pancreáticas. "
        "O controle glicêmico é monitorado pela hemoglobina glicada, que reflete a média glicêmica dos últimos 90 dias. "
        "O hipotireoidismo primário é tratado com reposição de levotiroxina sódica em dose única diária. "
        "A síndrome de Cushing resulta de hipercortisolismo crônico, seja endógeno ou exógeno. "
        "A insuficiência adrenal primária, ou doença de Addison, requer reposição de corticosteroides. ",
    ]

    base_text = " ".join(chapters)
    repetitions = (target_tokens // len(base_text.split())) + 5
    full_text = (base_text * repetitions)[:target_tokens * 5]
    return full_text


def tokenize_context(tokenizer, text: str, max_length: int = 12000):
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    num_tokens = tokens["input_ids"].shape[1]
    print(f"Tokens no contexto RAG simulado: {num_tokens}")
    return tokens