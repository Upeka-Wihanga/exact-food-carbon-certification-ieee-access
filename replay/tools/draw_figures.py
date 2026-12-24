"""Recreate Figs. 1 and 2 with Python 3.12 and reportlab 4.4.10.
Run in a writable directory. The two vector PDFs use only constructed examples.
These plotting dependencies are separate from the numerical replay.
"""
from fractions import Fraction as F
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

W=240
navy='#14304A'
blue='#006399'
teal='#006559'
orange='#A33D11'
muted='#385164'
pale='#EAF3FA'
grid='#B1C3CE'
def start(name,h):
    global c,H
    H=h
    c=Canvas(name+'.pdf',pagesize=(W,H),invariant=1)
    c.setTitle(name)
    c.setAuthor('Dunuhinga Wihanga')
def label(x,y,s,sz=8.5,col=navy,align='center',bold=False):
    font='Helvetica-Bold' if bold else 'Helvetica'
    c.setFillColor(HexColor(col))
    c.setFont(font,sz)
    w=c.stringWidth(s,font,sz)
    dx={'center':w/2,'left':0,'right':w}[align]
    assert x-dx>=-0.1 and x-dx+w<=240.1,(s,w)
    c.drawString(x-dx,H-y,s)
def line(x,y,u,v,col=muted,w=.7,dash=()):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.setDash(list(dash))
    c.line(x,H-y,u,H-v);c.setDash([])
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def arrow(x,y,v):
    line(x,y,x,v)
    for j in [-1,1]:line(x,v,x+j*2.3,v-3.3)
def dot(x,y,col,r=2.3):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,stroke=0,fill=1)
def bounds(X,T,y):
    values=[t*x+(1-t)*y for t in T for x in X]
    return min(values),max(values)
def example():
    assert bounds([2.5],[.5,1],5)==(2.5,3.75)
    assert bounds([2,4],[.5],6.8)==(4.4,5.4)
    start('fig1-workflow',200)
    box(1,1,238,34,navy)
    label(120,14,'Compare A with a fixed impact of 3 for B',9,'#FFFFFF',bold=True)
    label(120,27,'A = tX + (1 - t)Y     |     Initial impact range [1.5, 5.5]',8.2,'#FFFFFF')
    assert (bounds([2,4],[.5,1],1)[0],bounds([2,4],[.5,1],7)[1])==(1.5,5.5)
    arrow(120,35,45)
    box(41,46,158,18,pale)
    label(120,58,'First query: reveal factor Y',9,blue,bold=True)
    line(120,64,120,70);line(58,70,182,70)
    for x,y,col,q,r,interval,result,w in [
        (58,'5',blue,'Request factor X','X = 2.5','[2.5, 3.75]','Abstain','3 lies inside the range'),
        (182,'6.8',teal,'Request share t','t = 0.5','[4.4, 5.4]','B has lower emissions','3 is below the range')]:
        arrow(x,70,79)
        box(x-57,81,114,51,'#F0F5FA' if x==58 else '#E8F5F0')
        box(x-57,81,114,1.5,col)
        label(x,94,'Y = '+y,9,col,bold=True)
        label(x,109,q,9,navy,bold=True)
        label(x,124,'Reply: '+r,8.6)
        arrow(x,132,141)
        label(x,153,'A in '+interval,9.2,navy,bold=True)
        label(x,165,w,8.1,muted)
        box(x-57,174,114,22,navy if x==58 else teal)
        label(x,188,result,8.8,'#FFFFFF',bold=True)
    c.save()
def switching():
    # On this excerpt y>4, so conditional success is (y-4)/(y-2).
    b=F(31,5)
    nodes=[1+(b-1)*F(2*i+1,18) for i in range(9)]
    assert nodes[-1]==F(266,45) and max(nodes)<6<b
    p=lambda y:(y-4)/(y-2)
    assert p(F(6))==F(1,2) and p(F(5))==F(1,3) and p(b)==F(11,21)
    start('fig2-switch',202)
    label(2,10,'Conditional certification probability',9,navy,'left',True)
    c.translate(0,-11)
    x=lambda y:32+200*(float(y)-5)/1.2
    v=lambda z:127-104*(z-.3)/.25
    box(x(6),23,232-x(6),104,'#FDE9D9')
    for z in [.3,.35,.4,.45,.5,.55]:
        line(32,v(z),232,v(z),grid,.45)
        label(26,v(z)+2.6,'%.2f'%z,8,muted,'right')
    line(32,23,32,127);line(32,127,232,127)
    for j in range(7):
        u=5+j/5
        line(x(u),127,x(u),130)
        label(x(u),140,'%.1f'%u,8.2,muted)
    line(x(6),23,x(6),127,orange,.9,(2,2))
    line(32,v(.5),232,v(.5),blue,1.45,(5,2))
    path=c.beginPath()
    path.moveTo(x(5),H-v(p(5)))
    for j in range(1,241):
        y=5+j*.005
        path.lineTo(x(y),H-v(p(y)))
    c.setStrokeColor(HexColor(teal));c.setLineWidth(1.6);c.drawPath(path)
    dot(x(6),v(.5),navy)
    label(39,37,'Ask for X',8.5,blue,'left',True)
    label(88,17,'Factor X is better',8,blue,bold=True)
    label(215,17,'Share t',8,orange,bold=True)
    label(152,88,'Ask for t',8.5,teal,bold=True)
    line(139,80,x(5.56),v(p(5.56))+2,teal)
    label(192,60,'Tie at 6',8,navy,'right',True)
    line(191,54,x(6)-1,v(.5)+3,navy)
    for u in nodes:
        if u>=5:
            line(x(u),v(p(u))+2,x(u),124,muted,.65,(1,2))
            box(x(u)-2.1,122,4.2,4.2,navy)
    label(178,115,'5.911',8,navy,'right',True)
    label(132,153,'Observed value of Y',8.7,navy,bold=True)
    line(2,161,238,161,grid)
    box(3,169,4.8,4.8,navy)
    label(13,174,'Midpoints in view (2 of 9)',8.2,navy,'left')
    box(3,181,5,6,'#FDE9D9')
    line(3,181,3,187,orange,1)
    label(13,187,'No midpoint samples the interval (6, 6.2].',8.2,orange,'left',True)
    c.save()
if __name__=='__main__':
    example()
    switching()
