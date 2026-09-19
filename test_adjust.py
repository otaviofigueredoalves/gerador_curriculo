from services.ai_service import _adjust_keyword_frequency

data = {
    "resumo_adaptado": "Teste",
    "skills_adaptadas": "Python, Java",
    "experiencia_adaptada_1": "Nada"
}
frequent = [("ecossistema", 3), ("sucesso", 2)]
others = ["legado"]
out = _adjust_keyword_frequency(data, frequent, others)
print(out)
