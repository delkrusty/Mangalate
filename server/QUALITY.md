# Qualidade do servidor

O resultado automático é uma versão para revisar, não um scan final. Compare o original e a tradução antes de compartilhar.

## Como cada página é feita

1. **Detecção:** o detector CTD marca as linhas de texto. Se não achar nada, o detector padrão tenta de novo, para balões com letra serifada ou de explosão.
2. **Reparo de linhas (0.5.3):** duas caixas da mesma linha viram uma só, a união das duas, mesmo quando uma é mais larga e mais alta por causa do brilho da letra (janela de sistema) ou é só uma palavra dentro da caixa da linha; numa linha inclinada a conta é feita com o quadrilátero dela, para que as linhas de um parágrafo inclinado continuem separadas; linhas que a máscara do detector cobre, mas que ficaram sem caixa ou dividindo uma caixa com outra, ganham caixa própria. Uma caixa que corta as letras é ajustada a elas, mesmo quando a linha encosta na vizinha por um pontinho (as duas são separadas onde a tinta quase some). A primeira ou a última linha de um bloco que a máscara pega só em parte (uma faixa da altura de meia linha, a linha inteira colada à de baixo, ou só uma fileira fina por cima das letras, quando elas formam uma fileira de letras inteiras da mesma altura) ganha caixa pelas letras escuras da página; o resto de uma linha que já tem caixa ("ONE" depois de "I'LL GET") alarga essa caixa. Ao alargar uma caixa pelas letras da página, só conta como letra uma peça cheia (um risco fino e inclinado não) e com papel em volta (o desenho ao lado da linha não). As linhas da borda e o corte no vale do segundo ajuste valem nos dois modos: no padrão, uma fala sobre o desenho com papel em volta que antes ficava no original por falta de uma linha passa a ser traduzida, e o fundo atrás das letras pode sair manchado (escolha do Lucas: fala em inglês pesa mais que a mancha atrás dela). Linhas que o OCR descartou por baixa confiança ao lado de uma linha aceita são lidas de novo, e também as que ficam ao lado de uma linha relida (duas ou mais linhas seguidas no fim de uma fala). Depois disso, uma linha descartada que essa cadeia não alcançou, larga o bastante para ter palavras, também é lida de novo, e fica só se a leitura for texto em inglês: três palavras diferentes da lista ou mais, uma com três letras ou mais, e no máximo uma desconhecida para cada duas conhecidas (uma nota de tradutor em minúsculas itálicas era lida com confiança 0,1 e se perdia inteira; um desenho não se lê como palavras). A linha ao lado só dela passa pela mesma regra; uma que não passa fica sem leitura, e o bloco dela fica no original. A releitura só vale com duas letras diferentes ou mais: uma letra repetida ("JJJJ") é um desenho no balão, e ele fica fora da limpeza. Sem isso, essas linhas ficavam em inglês.
3. **OCR:** leitura das linhas (modelo 48px). Uma linha com palavra que a lista de inglês não conhece ("IROM", "PUTON", "BVT") é lida de novo guardando as leituras alternativas do próprio modelo, e fica a que tem mais palavras conhecidas e nenhuma desconhecida a mais, se o modelo a achou quase tão provável quanto a primeira. A imagem decide entre as letras ambíguas; a lista só desempata. Um nome que todas as leituras leem igual fica como está, números e as palavras A, I e O não contam para nenhum lado (um risco lido como "I" ou "1" não melhora a leitura), uma leitura de menos de três letras ou dígitos fica como está (um traço do desenho lido como "1" podia voltar "IT"), um pedaço de palavra partida entre duas linhas ("TERRI-", "-BLE") não é completado com outra palavra, a gagueira, o grito esticado e o honorífico ("B-BUT", "NOOOO", "SENPAI") ficam como foram lidos, um número de dois ou mais sinais não é trocado ("19" não vira "1"), e uma linha lida toda em maiúsculas não troca por uma leitura com minúscula ("SOUl" perderia as maiúsculas). Isso vale na primeira leitura das linhas e na linha descartada que é lida de novo ao lado do parágrafo (o resgate), que ainda é a primeira leitura dela: as outras releituras (halo, texto de lado ou empilhado) escolhem entre as próprias tentativas pelo texto e ficam como o motor lê.
4. **Balão ou arte:** cada fala é classificada pelo fundo ao redor das linhas. Fundo liso ou em degradê é balão: a fala é limpa e traduzida. Fundo com desenho é arte: a fala fica no original e a página é marcada para revisão. Texto escrito numa parte branca do desenho, com quatro ou mais traços finos (cabelo, linhas de velocidade) atravessando a margem até as letras, é traduzido, mas só as letras são limpas; o desenho em volta fica. O mesmo vale para uma fala com letras escuras sobre papel limpo que o desenho cruza tanto que a margem é classificada como arte, desde que pelo menos 45% da margem seja papel. Fala de letra escura com contorno branco (halo) escrita direto sobre o desenho também é traduzida: o modelo redesenha o fundo só onde estavam as letras e o halo (quando o detector marca o bloco inteiro, o desenho visto entre as letras, como linhas de velocidade, retícula ou um fundo preto que sai do bloco, fica fora; um ponto sobre a linha, da grossura do traço das letras, é limpo como pontuação mesmo com o halo fino), e a tradução ganha um halo branco justo, da cor medida logo ao lado dos traços das letras, pelo lado de fora (o miolo branco de uma letra contornada não conta), como o original. Uma letra que a máscara do detector toca é limpa inteira, e também letras desenhadas à mão que se encostam numa palavra só, se o pedaço fica dentro da caixa da linha e tem a altura de uma letra. Ela fica no original quando falta uma linha (inclusive uma palavra em inglês que o agrupamento juntou a um efeito em kana; a máscara que passa só um pouco das próprias letras não conta como linha), quando uma linha foi lida como sobra ("DP") ou quando a limpeza não cobre 85% da tinta das linhas. Assim, a arte em volta não é apagada para receber texto; só o fundo logo atrás das letras é refeito, e sobre desenho com detalhe (hachura, retícula, cabelo) ele pode sair manchado. Uma janela de sistema de webtoon de jogo (cor viva de um só tom em volta das linhas, letras mais claras que ela e uma linha clara reta nos quatro lados do texto) vira `janela`: é traduzida, limpa só dentro da moldura, e os botões do canto lidos pelo OCR saem da fala.
5. **Tradução:** pela IA escolhida. A IA recebe a memória da obra: os termos do glossário que aparecem na página e as falas das duas páginas anteriores do capítulo. Ela devolve, numa linha à parte, os nomes e termos da página; um termo só entra no glossário se estiver mesmo no texto lido, e a primeira tradução vale para as próximas. Um posto, classe ou título feito de palavras comuns do inglês é traduzido mesmo numa janela de jogo, e o glossário não aceita um substantivo comum mantido em inglês ("Constellation" no lugar de "Constelação"). Isso vale no app (que manda o nome da obra, do capítulo e o número da página) e no `batch.py`. Uma resposta incompleta ou fora do formato não é aceita como tradução. Uma fala devolvida igual ao original é letreirada quando não tem palavra em inglês (interjeição, grito, som, nome); com palavra em inglês, a IA tenta de novo, e o que ainda voltar igual fica no original e aparece como preservado na revisão.
6. **Limpeza:** LaMa, Large no modo Qualidade e MPE no Rápido. As dimensões da página são preservadas.
7. **Escrita:** fonte horizontal, sem cortar palavras e com espaço após a pontuação. Uma fala limpa letra por letra num balão de retícula usa o balão inteiro, achado pelo contorno escuro, quando a área lisa da limpeza deixaria a letra com menos de 75% da original; a letra não passa do tamanho original, e um quadro com traços dentro não conta como balão. Uma fala com halo sobre o desenho cuja letra sairia com menos de 85% da original pode usar o espaço do contorno antigo das letras e as partes limpas do retângulo das linhas, sem cobrir um traço do desenho nem passar para o outro lado dele; o tamanho mira a altura da maiúscula original, medida nas letras, e não passa dela. Uma janela de sistema é escrita dentro da moldura, longe dos botões, em Roboto Condensed Bold, em maiúsculas quando o original é, na cor medida das letras, sem contorno, e com a altura da maiúscula original; os colchetes [ ] do original ficam. Uma fala de letra clara sobre fundo escuro (mancha de tinta com retícula) cuja letra sairia com menos de 85% da original usa a mancha inteira, alisada, até uma altura de linha além do bloco original, com a altura da maiúscula medida antes da limpeza e na cor medida das letras.
8. **Emendas (webtoon):** um balão cortado entre duas páginas é traduzido inteiro, usando os pedaços das páginas vizinhas, e as duas metades combinam.

O `batch.py` gera um relatório de cada página (`review.json` e `revisao.md`). Com `--diagnostics`, salva também as máscaras, as regiões e as linhas reparadas ou relidas.

## O que ainda falha

- Onomatopeias e letras muito estilizadas podem ser lidas errado ou ignoradas.
- Fala de letra escura com halo branco sobre o desenho: sobre desenho com detalhe, o fundo refeito atrás das letras e do halo sai borrado (escolha do Lucas: fala em inglês pesa mais que essa mancha), um detalhe pequeno cercado pelo halo pode ser apagado como letra, e uma linha que o OCR perdeu deixa a fala inteira no original. Hoje os dois modos ("preservar" e "traduzir") fazem o mesmo no servidor.
- A IA às vezes erra gírias ou deixa um termo em inglês. O glossário aprendido mantém nomes e termos iguais; para corrigir um termo, edite o `glossario.csv` do lote e passe com `--glossary`.
- O tamanho do texto nem sempre aproveita bem o balão.

## Como testar uma mudança

Use páginas próprias ou autorizadas, de mangá (preto e branco) e de webtoon (colorido). 10 a 15 páginas de cada bastam para um teste rápido. Rode com `--pages` e `--diagnostics` e compare, página a página:

| Critério | O que conferir |
|---|---|
| Arte | Nada apagado fora dos balões |
| Balões | Texto original todo limpo, contorno intacto |
| Texto | Nenhuma fala faltando, duplicada ou trocada |
| Português | Sentido, tom e nomes corretos |
| Escrita | Texto dentro do balão, legível, sem palavra cortada |

Uma mudança só está pronta quando melhora as páginas que motivaram a mudança sem piorar as outras. Compilar, passar nos testes ou receber HTTP 200 não basta.

## Corpus e avaliação automática

O corpus é a lista fixa de trechos de teste, um por estilo (mangá P&B, manhwa colorido, webtoon, balão sem contorno, texto sobre a arte, página escura...). Ele fica só no PC, em `server/teste/corpus.json`, no formato de `server/corpus.exemplo.json`. Todo capítulo novo com estilo diferente que aparecer entra no corpus como um trecho a mais, e não só como uma correção.

```powershell
py avaliacao.py rodar --rodada base-<commit>                  # roda todos os trechos e mede
py avaliacao.py rodar --rodada base-<commit> --only pb-1,cor-1 # só alguns trechos
py avaliacao.py medir teste-curto/<rodada>                     # mede uma rodada que já existe
py avaliacao.py comparar teste-curto/<antes> teste-curto/<depois>
```

`rodar` usa `--no-memory`, porque a memória da obra aprende a cada rodada e duas rodadas só são comparáveis sem ela; um trecho com `"memoria": true` no corpus usa a memória. `medir` grava `avaliacao.json` e `avaliacao.md` na pasta da rodada. `comparar` grava `comparacao.md` na pasta de depois, lista as páginas cujos pixels mudaram e termina com código 1 se alguma página piorou numa métrica. As métricas, na ordem das prioridades:

| Métrica | O que conta |
|---|---|
| `falhou` | Página que saiu como o original por erro |
| `arte_longe` | Manchas de mudança longe de qualquer caixa de texto, onde o original tinha desenho (arte apagada ou borrada) |
| `restos` | Balões limpos onde ainda sobrou letra antiga escura no lugar das linhas originais |
| `fala_ingles` | Falas traduzidas que voltaram vazias, iguais ao original ou quase todas em inglês |
| `fala_preservada` | Fala de balão ou janela deixada no original |
| `letra_pequena` | Tradução com maiúsculas abaixo de 70% das maiúsculas originais |

Os números apontam as páginas a abrir; não substituem olhar a página inteira. Uma métrica que acusa algo que, olhando, está bom é um defeito da métrica: anote o caso e ajuste a métrica numa mudança própria.

### Nota do OCR

O gabarito (`server/teste/gabarito.json`, só no PC, nunca no git) tem o texto em inglês de cada página do corpus, transcrito olhando a imagem, com a caixa em coordenadas da página e o tipo: `balao`, `legenda`, `arte`, `nota` (nota do tradutor, ficha de personagem), `som` e `japones` (não se pede ao motor). Com ele, o OCR é medido sem gastar cota:

```powershell
py avaliacao.py rodar --rodada ocr-<commit> --so-ocr --imagem mangalate-translator-cpu:<nome>
py avaliacao.py ocr teste-curto/ocr-<commit> --antes teste-curto/ocr-<outro>
```

`--so-ocr` passa `--ocr-only` ao `batch.py`: detecção, OCR e a decisão de balão ou arte rodam como sempre, e a página para onde a tradução começaria (nenhuma IA é chamada, nada é limpo nem desenhado). Cada região vai para a fala do gabarito com que divide mais da menor das duas caixas (pelo menos metade). `ocr` grava `ocr.json` e `ocr.md` com, por trecho, por tipo e por tamanho da letra: letras erradas (sem contar espaços, maiúsculas, pontuação e apóstrofos), palavras erradas, falas perdidas (nenhuma região, fora sons) e juntadas (lidas dentro da região de outra fala), regiões fora do gabarito, as palavras trocadas e as falas com mais erro. Com `--antes`, grava `ocr-comparacao.md` com a tabela antes e depois e cada fala cuja leitura mudou, e termina com código 1 se alguma piorou. O campo medido é o texto que vai para a IA, depois das correções de palavras. O tamanho é a altura das maiúsculas do original (`letra.original` das regiões): pequena abaixo de 14 px, média de 14 a 24 px e grande de 24 px para cima; numa fala sem medida (perdida, juntada ou deixada na arte), ele é estimado pela caixa do gabarito.
