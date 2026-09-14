import os
import re
import json
import unicodedata
from google import genai
from google.genai import types

GEMINI_MODEL = "gemini-3.5-flash"
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
MAX_OUTPUT_TOKENS = int(os.environ.get("AI_MAX_OUTPUT_TOKENS", "16384"))
MAX_EXPERIENCES = 5
_KEYWORD_STOPWORDS = {
    "para", "com", "sem", "sobre", "entre", "ate", "desde", "como", "quando",
    "onde", "porque", "porem", "tambem", "nao", "sim", "mais", "menos", "muito",
    "muita", "muitos", "muitas", "este", "esta", "esse", "essa", "isso", "aquele",
    "aquela", "ele", "ela", "eles", "elas", "voce", "voces", "seu", "sua", "seus",
    "suas", "the", "and", "for", "with", "you", "your", "our", "not",
    "from", "that", "this", "these", "those", "able", "years",
    "year", "plus", "nice", "team", "teams", "role", "job", "company", "companies",
    "responsabilidades", "atribuicoes", "requisitos", "diferenciais", "beneficios",
    "atividades", "necessario", "desejavel", "vaga",
    "cargo", "area", "nivel", "superior",
    "completo", "ainda", "problemas", "familiaridade", "composition",
    "distribuido", "documentado", "componentizacao", "bibliotecas", "e/ou",
    "merge", "rebase", "side", "multi", "por", "das", "dos", "uma", "nas", "nos",
    "aos", "mas", "que", "boas", "complexos", "empresa",
    "codigo", "limpo", "testavel", "moderno", "ativo", "etc",
    # Termos genéricos que NUNCA devem ser palavras-chave técnicas
    "apaixonado", "apaixonada", "apaixonados", "apaixonadas",
    "sólida", "solida", "sólidos", "sólidas", "solidos", "solidas",
    "estratégico", "estratégica", "estratégicos", "estratégicas",
    "levantamento", "levantamentos",
    "desenvolvedor", "desenvolvedora", "desenvolvedores", "desenvolvedoras",
    "pleno", "junior", "sênior", "senior", "estagiario", "estagiária",
    "principais", "principal", "ciclo", "funcionalidades", "funcionalidade",
    "apoio",
    "ágeis", "agil", "ágil", "agis", "geis",
    "time", "times", "equipe", "equipes",
    # Termos genéricos adicionais comuns em descrições de vaga
    "trabalho", "trabalhos",
    "técnicos", "técnica", "técnicas", "tecnico",
    "diários", "diária", "diárias",
}

# Termos técnicos curtos que valem a pena capturar mesmo com poucos caracteres.
_SHORT_TECH_TOKENS = {"c#", "c++", "js", "ts", "go", "ai", "bi", "ui", "ux", "ml"}

_WORD_RE = re.compile(r"[a-z\u00e0-\u00ff][a-z\u00e0-\u00ff0-9\.\+#/\-]*")


def _strip_accents(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c))


def _count_keyword(word: str, counts: dict) -> None:
    if len(word) > 18:
        return
    if len(word) < 3 and word not in _SHORT_TECH_TOKENS:
        return
    if _strip_accents(word) in _KEYWORD_STOPWORDS:
        return
    counts[word] = counts.get(word, 0) + 1


def _others_sort_key(word: str):
    if word.endswith("ndo"):
        rank = 0
    elif word.endswith(("ar", "er", "ir")):
        rank = 1
    else:
        rank = 2
    return (rank, -len(word), word)


def _extract_job_keywords(text: str, max_frequent: int = 40, max_others: int = 200):
    counts = {}
    for raw in _WORD_RE.findall((text or "").lower()):
        token = raw.strip(".-/")
        _count_keyword(token, counts)
        if len(token) >= 8:
            for part in re.split(r"[/\-.]", token):
                if part and part != token:
                    _count_keyword(part, counts)

    frequent = sorted(
        [(w, c) for w, c in counts.items() if c >= 2],
        key=lambda item: (-item[1], item[0]),
    )[:max_frequent]
    frequent_set = {w for w, _ in frequent}
    others = sorted(
        (w for w, c in counts.items() if c == 1 and w not in frequent_set),
        key=_others_sort_key,
    )[:max_others]
    return frequent, others


def _format_job_keywords(keywords: list) -> str:
    return ", ".join(f"{w} ({c}x)" if c > 1 else w for w, c in keywords)


def _normalize_for_count(text: str) -> str:
    return _strip_accents(text.lower())


def _count_occurrences_in_text(text: str, word: str) -> int:
    norm_text = _normalize_for_count(text)
    norm_word = _strip_accents(word.lower())
    if not norm_word:
        return 0
    patterns = [re.escape(norm_word)]
    if not norm_word.endswith('s'):
        patterns.append(re.escape(norm_word + 's'))
    else:
        patterns.append(re.escape(norm_word[:-1]))
    total = 0
    for pat in patterns:
        total += len(re.findall(r'\b' + pat + r'\b', norm_text))
    return total


def _adjust_keyword_frequency(data: dict, frequent_keywords: list, other_keywords: list) -> dict:
    all_keywords = {}
    for w, c in frequent_keywords:
        all_keywords[w] = c
    for w in other_keywords:
        all_keywords[w] = 1

    fields_to_check = ["resumo_adaptado", "objetivo_adaptado", "carta_apresentacao", "titulo_adaptado"]
    for i in range(1, 10):
        fields_to_check.append(f"experiencia_adaptada_{i}")
        
    missing_frequent = []

    for w, target in all_keywords.items():
        norm_w = _strip_accents(w.lower())
        skills_text = data.get("skills_adaptadas", "")
        skills_list = [s.strip() for s in skills_text.split(",") if s.strip()]

        total = 0
        for field in fields_to_check:
            text = data.get(field, "")
            total += _count_occurrences_in_text(text, w)

        skills_count = sum(1 for s in skills_list if _strip_accents(s.lower()) == norm_w)
        skills_contribution = min(skills_count, 1)
        total += skills_contribution

        if total > target:
            if skills_count > 1:
                found = False
                new_skills = []
                for s in skills_list:
                    if _strip_accents(s.lower()) == norm_w:
                        if not found:
                            new_skills.append(s)
                            found = True
                    else:
                        new_skills.append(s)
                data["skills_adaptadas"] = ", ".join(new_skills)
                print(f"  Correção: reduzidas duplicatas de '{w}' nas skills")
        elif total == 0 and any(w == fw[0] for fw in frequent_keywords):
            missing_frequent.append(w)
    if missing_frequent:
        current_skills = data.get("skills_adaptadas", "")
        if current_skills:
            data["skills_adaptadas"] = current_skills + ", " + ", ".join(missing_frequent)
        else:
            data["skills_adaptadas"] = ", ".join(missing_frequent)
        print(f"  Correção: injetados {len(missing_frequent)} termos frequentes ausentes nas Habilidades")

    return data


def _gemini_generate(client, prompt: str, *, disable_thinking: bool):
    config_kwargs = {
        "temperature": 0.5,
        "response_mime_type": "application/json",
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    if disable_thinking:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )


def _is_gemini_config_error(error: Exception) -> bool:
    message = str(error).lower()
    return "thinking" in message or "thinking_budget" in message


def _call_gemini(client, prompt: str) -> str:
    try:
        response = _gemini_generate(client, prompt, disable_thinking=True)
    except Exception as e:
        if not _is_gemini_config_error(e):
            raise
        print(f"Gemini recusou o thinking_budget=0 ({e}); repetindo sem thinking_config...")
        response = _gemini_generate(client, prompt, disable_thinking=False)

    candidates = response.candidates or []
    if candidates and candidates[0].finish_reason == types.FinishReason.MAX_TOKENS:
        raise RuntimeError("A resposta da IA foi truncada pelo limite de tokens.")

    return (response.text or "").strip()


def _call_groq(prompt: str) -> str:
    """
    Fallback via Groq. Tenta os modelos em ordem até um responder.
    Levanta RuntimeError com mensagem amigável se nada funcionar.
    """
    try:
        from groq import Groq
    except ImportError as e:
        raise RuntimeError(
            "Fallback do Groq indisponível: o pacote 'groq' não está instalado. "
            "Rode 'pip install -r requirements.txt' e reinicie o aplicativo."
        ) from e

    groq_api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY não configurada. Adicione a chave no arquivo .env para habilitar o fallback automático."
        )

    groq_client = Groq(api_key=groq_api_key, timeout=120)

    # Permite fixar um modelo via env (GROQ_MODEL); os demais viram reserva.
    configured = (os.environ.get("GROQ_MODEL") or "").strip()
    models = ([configured] if configured else []) + [m for m in GROQ_MODELS if m != configured]

    last_err = None
    for model in models:
        for use_json_mode in (True, False):
            try:
                completion = groq_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You must output valid JSON only, without markdown formatting."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.5,
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                    reasoning_effort="low",
                    **({"response_format": {"type": "json_object"}} if use_json_mode else {}),
                )
            except Exception as e:
                last_err = e
                if getattr(e, "status_code", None) in (401, 403):
                    raise RuntimeError(
                        "GROQ_API_KEY inválida ou sem permissão. Verifique a chave no arquivo .env."
                    ) from e
                print(f"Erro no Groq (modelo {model}, json_mode={use_json_mode}): {e}")
                continue

            choice = completion.choices[0]
            text = (choice.message.content or "").strip()
            if getattr(choice, "finish_reason", None) == "length":
                last_err = RuntimeError(f"Resposta do Groq truncada por limite de tokens (modelo {model}).")
                print(last_err)
                break  
            if text:
                print(f"Fallback via Groq concluído com sucesso (modelo: {model}).")
                return text

            last_err = RuntimeError(f"O modelo {model} retornou resposta vazia.")
            print(f"O modelo {model} retornou resposta vazia (json_mode={use_json_mode}).")

    raise RuntimeError(
        "Nossos servidores de IA estão muito cheios no momento. Por favor, aguarde alguns instantes e tente novamente! "
        "(Gemini e Groq temporariamente indisponíveis)."
) from last_err


def _parse_json_safe(raw_text: str):
    """
    Converte o texto cru da IA em dict usando json_repair, tolerando pequenos
    desvios de formatação. Devolve None quando não for um objeto JSON válido.
    """
    if not raw_text:
        return None
    try:
        from json_repair import repair_json
        parsed = json.loads(repair_json(raw_text))
    except Exception as e:
        print(f"Erro ao parsear JSON da IA: {e}")
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_resume(data: dict) -> dict:
    """
    Normaliza o JSON da IA para o formato plano esperado pelo template DOCX.

    Corrige dois casos reais:
    - `skills_adaptadas` vindo como lista (renderizava "['A', 'B']" no Word);
    - experiências em nomes/formatos alternativos de chave.
    Também preenche TODOS os slots do template (mesmo os vazios) para que o
    docxtpl nunca receba uma variável indefinida.
    """
    if not isinstance(data, dict):
        return {}

    for key in ("titulo_adaptado", "objetivo_adaptado", "resumo_adaptado",
                "skills_adaptadas", "carta_apresentacao"):
        value = data.get(key)
        if isinstance(value, (list, tuple)):
            data[key] = ", ".join(str(item).strip() for item in value if str(item).strip())
        elif value is None:
            data[key] = ""
        else:
            data[key] = str(value)

    experiences = data.get("experiencias")

    # Alguns modelos devolvem as experiências já "achatadas", sem a lista.
    if not isinstance(experiences, list):
        experiences = []
        for i in range(1, MAX_EXPERIENCES + 1):
            title = data.get(f"titulo_experiencia_{i}")
            desc = data.get(f"experiencia_adaptada_{i}")
            if title or desc:
                experiences.append({"titulo_experiencia": title or "", "experiencia_adaptada": desc or ""})

    normalized = []
    for exp in experiences:
        if isinstance(exp, dict):
            title = exp.get("titulo_experiencia") or exp.get("titulo") or ""
            desc = (exp.get("experiencia_adaptada") or exp.get("descricao")
                    or exp.get("descricao_experiencia") or "")
        else:
            # Caso o modelo devolva uma string pura no lugar do objeto.
            title, desc = "", str(exp or "")
        if isinstance(title, (list, tuple)):
            title = ", ".join(map(str, title))
        if isinstance(desc, (list, tuple)):
            desc = " ".join(map(str, desc))
        normalized.append({
            "titulo_experiencia": str(title).strip(),
            "experiencia_adaptada": str(desc).strip(),
        })

    # Descarta blocos totalmente vazios e limita ao número de slots suportado.
    normalized = [e for e in normalized if e["titulo_experiencia"] or e["experiencia_adaptada"]]
    normalized = normalized[:MAX_EXPERIENCES]

    for i in range(MAX_EXPERIENCES):
        exp = normalized[i] if i < len(normalized) else {"titulo_experiencia": "", "experiencia_adaptada": ""}
        data[f"titulo_experiencia_{i + 1}"] = exp["titulo_experiencia"]
        data[f"experiencia_adaptada_{i + 1}"] = exp["experiencia_adaptada"]

    data["experiencias"] = normalized
    return data


def _completeness_score(data: dict) -> int:
    """Pontua quão completa está a resposta (usado para escolher a melhor entre provedores)."""
    score = 0
    for key in ("titulo_adaptado", "objetivo_adaptado", "resumo_adaptado",
                "skills_adaptadas", "carta_apresentacao"):
        if str(data.get(key, "")).strip():
            score += 1
    for exp in data.get("experiencias", []):
        if str(exp.get("titulo_experiencia", "")).strip():
            score += 1
        if str(exp.get("experiencia_adaptada", "")).strip():
            score += 1
    return score


def _is_resume_complete(data: dict, require_letter: bool = True) -> bool:
    """
    Verifica se a resposta não foi truncada. 'skills_adaptadas', 'carta' e as
    últimas experiências ficam no FIM do JSON — quando o modelo é cortado por
    limite de tokens eles vêm vazios, que era exatamente o bug relatado.

    `require_letter`: a carta é o ÚLTIMO campo do JSON. Para escolher entre
    provedores exigimos a carta (buscamos a resposta mais completa), mas na
    validação final ela não derruba o currículo inteiro — se o modelo foi
    cortado só na carta, o currículo (experiências/skills) continua completo.
    """
    required = ["titulo_adaptado", "resumo_adaptado", "skills_adaptadas"]
    if require_letter:
        required.append("carta_apresentacao")

    for key in required:
        if not str(data.get(key, "")).strip():
            return False

    experiences = [e for e in data.get("experiencias", []) if isinstance(e, dict)]
    if not experiences:
        return False

    # Uma experiência pela metade (sem título ou sem descrição) indica truncamento.
    for exp in experiences:
        if not str(exp.get("titulo_experiencia", "")).strip():
            return False
        if not str(exp.get("experiencia_adaptada", "")).strip():
            return False

    return True


def _generate_resume(prompt: str, api_key: str):
    """
    Tenta o Gemini e, se a resposta vier vazia/truncada/incompleta, tenta o Groq.
    Entre as respostas obtidas, devolve a MAIS COMPLETA — antes a primeira
    resposta (possivelmente truncada) era usada às cegas, gerando currículos
    sem a 2ª experiência e sem as habilidades.

    Retorna uma tupla (data_normalizada, provedor).
    """
    attempts = []  # (score, provedor, data)
    gemini_complete = False
    last_error = None

    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        gemini_raw = _call_gemini(client, prompt)
        if not gemini_raw:
            raise RuntimeError("O Gemini retornou uma resposta vazia.")
        gemini_data = _normalize_resume(_parse_json_safe(gemini_raw))
        if gemini_data:
            attempts.append((_completeness_score(gemini_data), "Gemini", gemini_data))
            gemini_complete = _is_resume_complete(gemini_data)
    except Exception as gemini_err:
        last_error = gemini_err
        print(f"Erro no Gemini: {gemini_err}")
        print("Alternando para o fallback via Groq...")

    # Só evita o Groq quando o Gemini já entregou um currículo completo.
    if not gemini_complete:
        try:
            groq_raw = _call_groq(prompt)
            groq_data = _normalize_resume(_parse_json_safe(groq_raw))
            if groq_data:
                attempts.append((_completeness_score(groq_data), "Groq", groq_data))
        except Exception as groq_err:
            last_error = groq_err
            print(f"Erro no Groq: {groq_err}")

    if not attempts:
        # Mensagens de negócio (RuntimeError) são repassadas; erros técnicos
        # (rede/SDK) viram a mensagem amigável padrão.
        if isinstance(last_error, RuntimeError):
            raise last_error
        if last_error is not None:
            print(f"Falha nos provedores de IA: {last_error}")
        raise RuntimeError(
            "Nossos servidores de IA estão muito cheios no momento. Por favor, aguarde alguns instantes e tente novamente!"
        )

    attempts.sort(key=lambda item: item[0], reverse=True)
    score, provider, data = attempts[0]
    print(f"Resposta escolhida: {provider} (completude {score}).")
    return data, provider


def adapt_resume(base_skills: str, job_description: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY")
    
    if not api_key or api_key == "":
        raise ValueError("GEMINI_API_KEY não configurada. Por favor, adicione sua chave no arquivo .env")

    # Extrai os termos da vaga para o modelo cobrir tudo sem stuffing.
    frequent_keywords, other_keywords = _extract_job_keywords(job_description)
    frequent_hint = _format_job_keywords(frequent_keywords) if frequent_keywords else \
        "(sem termos recorrentes detectados — cubra as principais palavras-chave da vaga)"
    others_hint = ", ".join(other_keywords) if other_keywords else "(sem termos adicionais relevantes)"

    prompt = f"""
Você é um especialista em recrutamento e redator de currículos otimizados para ATS (Applicant Tracking Systems).
Sua tarefa é analisar as habilidades/experiências passadas de um candidato e a descrição de uma vaga alvo, adaptando os textos sob as seguintes regras, buscando o equilíbrio perfeito entre pontuação no ATS e extrema naturalidade para leitura humana:

0. IDIOMA DO CURRÍCULO (CRÍTICO): Se a descrição da vaga alvo estiver em INGLÊS, você DEVE OBRIGATORIAMENTE traduzir e gerar TODO o conteúdo do currículo (resumo, experiências, títulos, carta de apresentação, etc.) em INGLÊS. Se a vaga estiver em português, gere em português. 

1. INTEGRAÇÃO NATURAL DE PALAVRAS-CHAVE: Use as listas [TERMOS-CHAVE FREQUENTES NA VAGA] e [OUTROS TERMOS CITADOS NA VAGA] abaixo. Tente cobrir o MÁXIMO POSSÍVEL dos termos (técnicos, comportamentais e de negócio) integrando-os de forma perfeitamente orgânica nas frases. Se a vaga pedir "banco de dados" e a lista de palavras-chave tiver "relacionais" ou "queries", use "bancos relacionais" e "queries" naturalmente no texto. IMPORTANTE: Se o currículo for em português mas a vaga exigir termos pontuais em INGLÊS (ex: design, develop, test, features, application), MANTENHA-OS em inglês (não traduza "design" para "desenho"). Priorize a HUMANIZAÇÃO absoluta: o texto deve fluir de forma profissional e autêntica. Se um termo não fizer o menor sentido no seu histórico, você pode omiti-lo, mas esforce-se para adaptar o vocabulário das suas experiências reais aos sinônimos exatos exigidos pela vaga. O resumo deve ser conciso e ter no máximo 2 páginas.

1a. ANTI-STUFFING CRÍTICO (EVITE EXCESSO): É essencial evitar keyword stuffing. Se a vaga cita uma tecnologia (como "php" ou "java") apenas 2 ou 3 vezes, LIMITAR estritamente o número de repetições no currículo para se igualar à vaga. NUNCA repita um termo 8x se ele não for o foco absoluto. Reduza as ocorrências e substitua excessos por termos genéricos (ex: "linguagem", "ferramenta").

2. CORRESPONDÊNCIA EXATA DE FREQUÊNCIA (CRÍTICO): Você DEVE OBRIGATORIAMENTE fazer com que cada palavra da lista de [TERMOS-CHAVE FREQUENTES] apareça no currículo EXATAMENTE o mesmo número de vezes indicado. Exemplo: se a lista pedir "cache (3x)", a palavra "cache" deve aparecer exatamente 3 vezes somando todo o currículo (Resumo + Experiências + Habilidades). Se pedir "bancos (2x)", deve aparecer exatamente 2 vezes. Distribua essas repetições de forma inteligente e orgânica pelas frases para manter a humanização, mas não falhe na contagem! A lista de Habilidades deve conter a tecnologia apenas 1 vez; coloque as repetições restantes no texto corrido.

3. VERBOS DE AÇÃO (TODA FRASE): A PRIMEIRA palavra de CADA frase do resumo e das descrições de experiência deve ser um verbo de ação forte. NUNCA comece uma frase com substantivo, gerúndio, ou "Atuação".

4. NÚMEROS E MÉTRICAS (OBRIGATÓRIO): Adicione números e métricas explicitamente sempre que possível (%, R$, quantidade de pessoas/projetos, redução de tempo). Se o histórico mencionar "equipe", tente extrair ou inferir logicamente a grandeza (ex: se era um squad, "equipe de 5 pessoas"). Se liderou "vários projetos", cite "múltiplos projetos". Quantifique para aumentar sua pontuação ATS sem inventar falsidades absolutas.

5. FORMATO DE DATA ÚNICO (PADRONIZAÇÃO EXTREMA): Use um formato único e absoluto em TODO o currículo: APENAS O ANO ("YYYY"). É estritamente PROIBIDO usar meses (nada de "Month YYYY", "Mês YYYY", "01/2026", "Jan", "Janeiro"). Remova todos os meses. Em período em andamento use "YYYY – Atual"; em encerrado "YYYY – YYYY"; no mesmo ano, só "YYYY". Utilize exatamente esse padrão.

6. SEM SÍMBOLOS OU GRÁFICOS: Nunca use emojis, gráficos ou símbolos. Ao citar proficiência, use palavras (ex: "inglês fluente", "conhecimento avançado").

7. FORMATO CORRIDO (SEM BULLET POINTS): Sistemas ATS podem falhar ao ler bullet points ou colunas. Escreva tudo de forma corrida, separando no máximo por quebras de linha. NUNCA use marcadores de lista. Mantenha cada frase enxuta (aprox. 15 a 25 palavras) para não desequilibrar o tamanho dos tópicos.

8. TÍTULO: Copie o cargo da vaga INCLUINDO o nível/senioridade (ex.: "Desenvolvedor Pleno"), no formato "Cargo | Palavra-Chave 1 | Palavra-Chave 2". O nível nunca pode ser omitido: se a vaga exige "Pleno", o título deve conter "Pleno". Normalize formas com gênero do anúncio (ex.: "Desenvolvedor(a)" vira "Desenvolvedor"; "Analista(a)" vira "Analista").

9. OBJETIVO: Escrever de forma direta o cargo, área e função que gostaria de atuar.

10. RESUMO: Comece com um verbo de ação e um posicionamento profissional (ex.: "Desenvolvo sistemas corporativos..." ou "Construí APIs REST..."). TODAS as frases começam com verbo de ação. Foque em cases do histórico relevantes para a posição, encaixando os termos-chave na frequência correta (sem stuffing) e incluindo números verdadeiros.

11. EXPERIÊNCIAS (Título e Descrição): Crie um campo 'experiencias' que seja uma LISTA (array) JSON contendo objetos para cada empresa do histórico. Cada objeto deve ter 'titulo_experiencia' no formato "Empresa - Cargo - 2026 – Atual" (ou "2024 – 2025"; se início e fim forem o mesmo ano, use só "2024"), usando SEMPRE só o ano, e 'experiencia_adaptada' com a descrição composta por frases iniciadas por verbos de ação, por ao menos uma quantidade verdadeira do histórico e respeitando o TAMANHO definido na regra 17 (4 a 5 linhas).

12. SKILLS (Skillset): Liste, separados por vírgula, TODAS as tecnologias centrais da vaga que o candidato realmente domina. As linguagens, frameworks, bancos de dados e ferramentas exigidos nos requisitos da vaga DEVEM obrigatoriamente aparecer aqui, mesmo que já tenham sido citados no texto. Complete com outras ferramentas relevantes do histórico. Nunca inclua tecnologia que o candidato não tenha.

13. VERACIDADE: Nunca invente experiências, empresas, cargos, tecnologias ou métricas que o candidato não citou.

14. CARTA DE APRESENTAÇÃO: Crie uma cover letter (carta de apresentação) persuasiva e curta (3 a 4 parágrafos), alinhando as experiências base com os requisitos da vaga. Inicie com uma saudação formal/moderna e finalize com uma chamada para ação.

15. FORMATO JSON E QUEBRAS DE LINHA: NUNCA insira quebras de linha reais dentro das strings do JSON (use \\n para quebras na carta de apresentação ou no resumo). NUNCA use aspas duplas (") dentro dos textos (use aspas simples). Seu retorno deve ser um JSON perfeitamente válido e escapado.

16. PONTUAÇÃO: Todos os textos descritivos (resumos, objetivos e descrições de experiências) devem terminar obrigatoriamente com um ponto final (.).

17. TAMANHO DAS DESCRIÇÕES DE EXPERIÊNCIA (LINHAS): Cada 'experiencia_adaptada' deve ocupar de 4 a 5 linhas quando renderizada — o layout do currículo comporta aproximadamente 70 a 80 caracteres por linha. Use como alvo: 4 linhas ≈ 230 a 300 caracteres (~35 a 48 palavras); 5 linhas ≈ 320 a 360 caracteres (~50 a 57 palavras). Escreva a descrição como um único parágrafo corrido, SEM quebras de linha manuais: o número de linhas resulta apenas da quebra automática. Use de 2 a 3 frases (todas iniciando por verbo de ação) para atingir esse tamanho. Quando houver 3 experiências, a SOMA das linhas deve ser EXATAMENTE 13 — isto é, uma experiência com 5 linhas e as outras duas com 4 linhas (ex.: 4/5/4; a ordem não importa). Nunca produza descrição com menos de 4 nem com mais de 5 linhas. A veracidade (regras 4 e 13) prevalece: nunca invente fatos nem encha linguiça para alcançar o tamanho; se o histórico do período for curto, aproxime o tamanho o máximo possível sem inventar.

CHECKLIST FINAL (revise silenciosamente antes de responder):
- Incluiu as soft skills, verbos e termos de negócio descritos na vaga (ex: senso de dono, ecossistema)?
- NENHUM termo está em excesso (keyword stuffing)? Especialmente tecnologias como "php", reduziu para igualar à vaga?
- As datas estão ESTRITAMENTE em formato "YYYY" ou "YYYY - Atual" sem nenhum nome de mês?
- Adicionou números/métricas explícitos (%, R$, quantidade) de forma humanizada nas experiências?
- A primeira palavra de CADA frase (resumo e experiências) é um verbo de ação?
- O título inclui o nível/senioridade exato da vaga (ex.: "Pleno")?
- Cada 'experiencia_adaptada' fica entre 4 e 5 linhas? Havendo 3 experiências, a soma é exatamente 13 linhas (uma com 5 e duas com 4)?
- As tecnologias centrais da vaga aparecem na lista de Habilidades (cada uma 1x)?
- Todas as datas estão no formato só-ano ("YYYY", "YYYY – YYYY" ou "YYYY – Atual"), sem mês inventado?

[TERMOS-CHAVE FREQUENTES NA VAGA — cada termo deve aparecer NO CURRÍCULO exatamente o número de vezes indicado entre parênteses]:
{frequent_hint}

[OUTROS TERMOS CITADOS NA VAGA — inclua apenas os que tiverem respaldo no histórico, no máximo 1 vez cada]:
{others_hint}

[HABILIDADES E EXPERIÊNCIAS BASE DO CANDIDATO]:
{base_skills}

[DESCRIÇÃO DA VAGA ALVO]:
{job_description}

Forneça o resultado EXATAMENTE no formato JSON abaixo, garantindo chaves e formato adequados:
{{
    "titulo_adaptado": "Desenvolvedor Pleno | PHP | Laravel",
    "objetivo_adaptado": "Cargo, área e função que gostaria de atuar.",
    "resumo_adaptado": "Texto corrido com cases de sucesso e experiências relevantes para a posição.",
    "experiencias": [
        {{
            "titulo_experiencia": "Empresa 1 - Cargo - 2026 – Atual",
            "experiencia_adaptada": "Desenvolvi ... Implementei ... Otimizei ...."
        }},
        {{
            "titulo_experiencia": "Empresa 2 - Cargo - 2024 – 2025",
            "experiencia_adaptada": "Criei ... Integrei ... Estruturei ...."
        }},
        {{
            "titulo_experiencia": "Empresa 3 - Cargo - 2024",
            "experiencia_adaptada": "Automatizei ... Documentei ...."
        }}
    ],
    "skills_adaptadas": "PHP, Laravel, Vue.js, MySQL, Redis",
    "carta_apresentacao": "Olá, [Nome ou Empresa]... \\n\\nCorpo da carta focando nos resultados... \\n\\nEncerramento."
}}
"""

    data, provider = _generate_resume(prompt, api_key)
    data = _adjust_keyword_frequency(data, frequent_keywords, other_keywords)

    if not _is_resume_complete(data, require_letter=False):
        print(f"Resposta incompleta após o ajuste de palavras-chave (provedor {provider}).")
        raise RuntimeError(
            "A IA retornou um currículo incompleto (resposta truncada). "
            "Por favor, tente novamente em alguns instantes."
        )

    return data
