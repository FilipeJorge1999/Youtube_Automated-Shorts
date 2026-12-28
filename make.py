import os,sys,json;sys.path.insert(0,'.');os.environ.setdefault('GEMINI_API_KEY','x')
import make_real as make
p=json.load(open('plan.json'));s,g=p['series']
sc={"topic":"E se a luz andasse à velocidade de uma bicicleta?","title":"E se a Luz Fosse Lenta?","description":"d","tags":["luz"],"sentences":["E se a luz andasse à velocidade duma bicicleta?", "Ela dá sete voltas à Terra num segundo, mas aqui rastejava.", "Ligavas o interruptor e a parede só brilhava segundos depois.", "Na rua, vias um amigo como ele estava no passado.", "Como nada a supera, nenhum carro conseguia acelerar.", "A luz do Sol demorava mil anos, vinda da Idade Média.", "Pedalavas mais rápido do que a própria luz?"],"headlines":["Luz a pedais?", "Sete voltas num segundo", "Lâmpada com atraso", "Pessoas no passado", "Carros bloqueados", "Sol da Idade Média", "Vences a luz?"]}
out=make.polish(sc,s,"Começa com a pergunta 'E se...?'.")
print(*out['sentences'],sep='\n')
t=p['queue']['golpe'][0]
print('--- golpe');out=make.write_script(g,t,2,[],g['hooks'][1],300,False);print(*out['sentences'],sep='\n')
