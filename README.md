# YouTube agent

Publica um YouTube Short por dia, sozinho, às 9h de Lisboa, e aprende com as visualizações em cada execução.

| Parte | Onde corre | Custo |
|---|---|---|
| `make.py`: guião → voz → vídeo → YouTube → Google Drive | GitHub Actions (`.github/workflows/publish.yml`) | 0 créditos Claude; Gemini no nível gratuito |
| Teste de ganchos e novos temas a partir das visualizações (`pick_hook`, `refill_queue`) | a mesma execução | 0 |
| `REVIEW.md`: estratégia e ROI | quando pedires ao Claude | 1 execução curta |

Voz: OmniVoice (grátis, offline, clona sempre a mesma voz de `voices/e-se.wav`); se falhar, Gemini TTS, depois Piper. **Atenção:** o modelo OmniVoice é só para uso não comercial (CC-BY-NC). Quando o canal for monetizado, muda `"tts"` para `"gemini"` em `plan.json`. Música original gerada no código.
Drive: cada MP4 é arquivado na pasta "youtube-agent videos", criada pelo agente. Na pasta `DRIVE_INBOX_ID` podes largar `.txt` com ideias de temas (uma por linha) e `.mp3` de música (tem de ser tua ou livre de direitos).

## Configuração (uma vez, ~20 min)

1. **Chave Gemini**: https://aistudio.google.com/apikey
2. **Projeto Google Cloud** (https://console.cloud.google.com): ativa *YouTube Data API v3*, *YouTube Analytics API* e *Google Drive API*.
   - Ecrã de consentimento OAuth: tipo *External*, depois **Publish app → In production**. Em modo *Testing* o token expira ao fim de 7 dias.
   - Clients → Create client → **Web application**, redirect URI `https://developers.google.com/oauthplayground`. Guarda o ID e o secret.
3. Tokens em https://developers.google.com/oauthplayground (⚙️ → *Use your own OAuth credentials*), um de cada vez:
   - `GOOGLE_REFRESH_TOKEN` com os scopes `youtube.upload youtube.readonly yt-analytics.readonly`
   - `GOOGLE_DRIVE_TOKEN` com `drive.file drive.readonly` (arquivo dos vídeos e downloads da pasta inbox). A Google não deixa pedir Drive e YouTube na mesma autorização.
4. **Auditoria YouTube** (obrigatória para vídeos públicos): https://support.google.com/youtube/contact/yt_api_form. Até ser aprovada, o YouTube força os uploads feitos pela API a ficarem **privados**, e não há forma de contornar isto.
5. No repositório GitHub → Settings → Secrets and variables → Actions:
   - Secrets: `GEMINI_API_KEY`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REFRESH_TOKEN`, `GOOGLE_DRIVE_TOKEN`
   - Variable (opcional): `DRIVE_INBOX_ID`, o ID da tua pasta inbox (a parte final do link da pasta na Drive)
6. Actions → publish → **Run workflow** para testar já.

## Gemini sobrecarregado
As execuções da noite esperam pelos modelos bons do Gemini (nova tentativa a cada 15 min). Com o segredo `MISTRAL_API_KEY` (plano grátis da Mistral), o Mistral Large entra logo que o Gemini falhe, sem esperar. O modelo leve e os GitHub Models só entram se já não houver outra execução a tempo das 9h.

## Séries
- **E se...?** (2 em cada 3 episódios): os temas novos são propostos pelo Gemini a partir das visualizações.
- **O Golpe** (1 em cada 3): golpes reais, com imagem de banda desenhada (`"look": "comic"`). Os temas trazem os factos já confirmados em fontes; quando a fila acaba, a série para até haver casos novos.

## Mudar coisas
Séries, voz, cores, fila de temas e o teste de gancho em curso estão todos em `plan.json`. O agente atualiza este ficheiro em cada execução; tu também podes.
Testes: `python test_make.py`. Teste local sem publicar: `python make.py` sem as variáveis Google cria só `out/*.mp4`.

## Canal em inglês

Com o segredo `GOOGLE_REFRESH_TOKEN_EN` (mesmo cliente OAuth e mesmos scopes do `GOOGLE_REFRESH_TOKEN`, mas a escolher o canal inglês na página da Google), cada episódio sai também em inglês no mesmo dia: português às 9h, inglês às 18h de Lisboa. Usa as mesmas imagens, um guião traduzido e a voz Kokoro (Apache 2.0, pode ser monetizada). Sem o segredo, só sai em português. Se a versão inglesa falhar, a portuguesa sai na mesma.

`english_only` faz só a versão inglesa do episódio que está em `flow/`; com `dry_run`, guarda o MP4 sem publicar.
