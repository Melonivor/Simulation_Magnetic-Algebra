# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 09:05:15 2026

@author: figar
"""

import sys
import math
pi = math.pi

import numpy as np
rndm = np.random.default_rng()        #random number generator
det = np.linalg.det
norm = np.linalg.norm
from numpy import matmul, sqrt, transpose, cross


import sympy
from sympy import Matrix, symbols, simplify #solve_poly_system
#from sympy import solve_triangulated
#from sympy import eye as id
#from sympy.solvers import solve



Id = np.array([[1,0,0],
               [0,1,0],
               [0,0,1]])

Null = np.zeros([3,3])
Sd = np.array([[0,1],
               [1,0]])


## pushforward from Cylinder to Sphere
def pushforward(theta, height):
    
    radius = 1-np.multiply(height,height)
    radius = sqrt(radius)
    x = np.multiply(radius, np.cos(theta))
    y = np.multiply(radius, np.sin(theta)) 
    
    return np.array([x, 
                     y, 
                     height])



## P_M assembly
def PM_assemble(magnet, loc, pr):
    PM_mat=np.zeros([3,3])
    for i in range(0,3):
        PM_mat = PM_mat + (matmul(loc[i,:], magnet))*pr[i,:,:]
    return 5*PM_mat

## magnet: [n,1]-column; Polar, loc: [1,n]-row; pr: [n,3,3]-tensor
def FM_assembly(magnet, Polar, loc, pr):
    MP = matmul(magnet, Polar)
    EM_mat = MP + transpose(MP) + matmul(Polar,magnet)*Id
    PM_mat=np.zeros([3,3])
    for i in range(0,3):
        PM_mat = PM_mat + (matmul(loc[i,:], magnet))*pr[i,:,:] 
    return EM_mat - 5*PM_mat
    
## open a file for writing in the outputs

MagFile = open('Magnetic_Algebra_Simulation.txt','w')
MagFile.write('This file contains the outputs of the simulation. \n \n')

#### input the Field Piont and the Magnets' positions 

## field point, i.e., location of the micro-bot
fp = np.array([0,1,0])  
fieldP = np.array([fp, fp, fp])

## locations of the actuating Magnets as Row Vectors
magP = np.array([[2,-2,0],
                 [-3,0,0],
                 [-2,1,0]])

## relative locations between the bot and the Magnets
p = np.array(fieldP - magP)



########  Numerical Methods for Principal Eigenvalues and Eigenvectors
## gradient matrix assembly
P = np.array([0,0,0])
pp = np.zeros([3,3,3])

for i in range(0,3):
    s = np.linalg.norm(p[i,:])
    P = P + p[i,:]/(s**5)
    pp[i,:,:] = matmul(transpose([p[i,:]]), np.array([p[i,:]]))
    pp[i,:,:] = pp[i,:,:]/(s**7)
    
## make P a 2D array/list
P = np.array([P])
#print('P', P)





## generate n points on Cyliner
n=10000                              # num of sample points
Theta = 2*pi*rndm.random(n)
Height = 2*rndm.random(n)-1           #sampling n points on the cylinder
#print('Points on Cylinder', Theta, Height)

## actuating magnetic moments sampled on unit Sphere
Moment = pushforward(Theta, Height)
mBot = Moment



#%% assemble F_M and compute its eigenvalues & eigenvectors

FM = np.zeros([n,3,3])
EignValue = np.zeros([n,3])
EignVec = np.zeros([n,3,3])
primeEign = np.zeros(n)
MFM = np.zeros(n)
AlgnForce = np.zeros(n)
#mFM = np.zeros([n,n])
for i in range(0,n):
    M = np.transpose([Moment[:,i]])
    #MP = np.matmul(M,P)
    #E_M = MP + transpose(MP) + matmul(P,M)*Id
    #P_M = PM_assemble(M, p, pp)
    F_M = FM_assembly(M, P, p, pp)
    FM[i,:] = F_M
    
    EignValue[i,:],EignVec[i,:]=np.linalg.eig(F_M)
    primeEign[i] = np.max(EignValue[i,:])
    MFM[i] = matmul(matmul(Moment[:,i], F_M),M)[0]
    AlgnForce[i] = norm(matmul(Moment[:,i], F_M))
    
    

# %% Max-Force and Configuration by brute-force

charlen = norm(P)
threshold = 0.0001*charlen # numerical tolerance

MaxMFM = np.max(MFM)
print('Maximal MFM =', MaxMFM)


maxAlgnForce = np.max(abs(AlgnForce))
print('Maximal aligned Force =', maxAlgnForce)
WorstAlgnConfig = np.argwhere(abs(AlgnForce) >= maxAlgnForce - threshold)
#WorstAlgnConfig = np.squeeze(WorstAlgnConfig)
print('Worst aligned Configuration', WorstAlgnConfig)


#MaxActForce = np.max(mFM)
#print('Maximal Actual Force =', MaxActForce)
# np.argmax()


maxEigenForce = np.max(abs(primeEign))
print('Maximal EigenForce = ', maxEigenForce)


WorstEignConfig = np.argwhere(abs(primeEign) >= maxEigenForce - threshold)
#WorstEignConfig = np.squeeze(WorstEignConfig)
print('Worst EigenConfiguration', WorstEignConfig)


max_AlgnConfig = []
for i in range(0, len(WorstAlgnConfig)):
    max_AlgnConfig.append(
                          Moment[:,np.squeeze(WorstAlgnConfig[i])]
                         )

max_EignConfig = []
for i in range(0,len(WorstEignConfig)):
    max_EignConfig.append(
                          Moment[:,np.squeeze(WorstEignConfig[i])]
                         )
    

DistMatrix = np.zeros([len(max_AlgnConfig),len(max_EignConfig)])
for i in range(0,len(max_AlgnConfig)):
    for j in range(0,len(max_EignConfig)):
        Dist = math.dist(max_AlgnConfig[i], max_EignConfig[j])
        Dist_Antipode = math.dist(max_AlgnConfig[i], -max_EignConfig[j])
        DistMatrix[i,j] = np.min([Dist, Dist_Antipode])

print('Error between max_eigenforce and max_alignedforce = ', 
      abs(maxEigenForce - maxAlgnForce))

print('Error in Position between max_eigenforce and max_alignedforce = ',
      np.max(DistMatrix))







# %% Analytic Method for Pricipal Eigen-Problem with Planar Configuration

if det(p)!=0:
    print('not planar')
    sys.exit()
else:
    print('planar configuration')
    
if  norm(cross(p[1,:],p[2,:]))!=0:
    nv = cross(p[1,:],p[2,:])
elif cross(p[2,:],p[3,:])!=[0,0,0]:
    nv = cross(p[2,:],p[3,:])
else:
    print('all on the same line, trivial')
    sys.exit()


nv = nv/norm(nv)
x,y,z=symbols('x,y,z')
m = Matrix([x,y,z])


Q = cross(nv/norm(nv), P)
P0 = P/charlen
Q0 = Q/charlen

C = np.array([P0[0],Q0[0]])
FP = FM_assembly(transpose(P0), P, p, pp) # FM matrix for the unit vector P0
FQ = FM_assembly(transpose(Q0), P, p, pp) # FM matrix for the unit vector Q0

P_P = PM_assemble(transpose(P0), p, pp)
#P_P = matmul(matmul(C,P_P),transpose(C)) # P_P w.r.t. basis {P0,Q0}
P_Q = PM_assemble(transpose(P0), p, pp)
P_Q = matmul(matmul(C,P_Q),transpose(C)) # P_Q w.r.t. basis {P0,Q0}


#%% Force&Set B: Intersection of Curves

EEq_P = (m.T)*Matrix(FP)*m-Matrix(P0)*m
EEq_P = (simplify(EEq_P))[0,0]
EEq_Q = (m.T)*Matrix(FQ)*m-Matrix(Q0)*m
EEq_Q = (simplify(EEq_Q))[0,0]
EEq_n = z
Sol_EEq = sympy.nonlinsolve([EEq_P, EEq_Q, EEq_n], [x,y,z])

num = len(Sol_EEq)
M = transpose(list(map(list, Sol_EEq)))
M = M.astype(np.float64)
Force_B = np.zeros(num)

for i in range(0,num):
    
    lenM = norm(M[:,i])
    if lenM != 0:
        M[:,i] = M[:,i]/lenM
        FM = FM_assembly(transpose([M[:,i]]), P, p, pp)
        
        Force_B[i] = norm(matmul(M[:,i],FM))
    
Max_Force_B = np.max(Force_B)
print('max Force B', Max_Force_B)
maxWhich_B = np.argwhere(Force_B >= Max_Force_B - threshold)
                        
                        

maxWhere_B = []
for i in range(0,len(maxWhich_B)):
    j = maxWhich_B[i]
    maxWhere_B.append(np.squeeze(np.transpose(M[:,j]))) 

# maxWhere_B store max Force_B configuration as row vectors
    



# %% Force&Set A: PMM = P

eignP_Q, eign_m = np.linalg.eig(P_Q)
#print('eignvec norm', norm(eign_m[:,0]))

PI = np.array([[1,1],
               [1,-1]])
m_pi = matmul(eign_m, PI)  # \hat{m} w.r.t. the basis (P0,Q0)
m_pi = matmul(transpose(C), m_pi) # \hat{m} in lab coordinates

## Gamma is Gamma/|P| in the paper
Gamma = matmul(transpose(m_pi),matmul(P_P,m_pi))/(2*charlen)





M_hat = np.zeros([2,2,3])
Force_A = np.zeros([2,2])
for i in range(0,2):
    if abs(Gamma[i,i])>=1:
        weight = 1/abs(Gamma[i,i])
        W = [[np.sqrt(1-weight),np.sqrt(weight)],
             [np.sqrt(1-weight),-np.sqrt(weight)]]
        M_hat[i,:,:] = matmul(W,[nv,m_pi[:,i]])
        Force_A[i,:] = 2*transpose(matmul(M_hat[i,:,:], transpose(P)))
        
Max_Force_A = np.max(abs(Force_A))
print('maxForce_A', Max_Force_A)
maxWhich_A = np.argwhere(abs(Force_A) >= Max_Force_A - threshold)
                        

maxWhere_A = []
for k in range(0,len(maxWhich_A)):
    i = maxWhich_A[k][0]
    j = maxWhich_A[k][1]
    maxWhere_A.append(M_hat[i,j,:])
    #print('maxWhich_A[k]', maxWhich_A[k])
    #print('k, maxWhere_A', k, maxWhere_A)
    

    
   

        

        
        

# %% Pick the analytic-max

AnalyticMax = np.max([charlen, Max_Force_A, Max_Force_B])
print('maximal Analytic Force = ', AnalyticMax)
print('Error in the Magnitude of max_Force = ', abs(AnalyticMax - maxEigenForce))



if AnalyticMax == charlen:
    print('Det[FF] = 0')
    MagFile.write('Det[FF] = 0 \n')
    
    
    
if AnalyticMax == Max_Force_A:
    print('max is in Set A', maxWhere_A)
    MagFile.write(f'max is in Set A: {np.squeeze(maxWhere_A)} \n')
    DistMatrix = np.zeros([len(maxWhere_A),len(WorstEignConfig)])
    Distance = np.zeros(len(maxWhere_A))
    for i in range(0,len(maxWhere_A)):
        for j in range(0,len(WorstEignConfig)):
              DistMatrix[i,j] = math.dist(maxWhere_A[i],max_EignConfig[j])
        Distance[i] = np.min(DistMatrix[i,:])
    print('Position Error in terms of Distance = ', np.max(Distance))
    
    
        
        
if AnalyticMax == Max_Force_B:
    print('max is in Set B', maxWhere_B)
    MagFile.write(f'max is in Set B: {np.squeeze(maxWhere_B)} \n')
    DistMatrix = np.zeros([len(maxWhere_B),len(WorstEignConfig)])
    Distance = np.zeros(len(maxWhere_B))
    for i in range(0,len(maxWhere_B)):
        for j in range(0,len(WorstEignConfig)):
              DistMatrix[i,j] = math.dist(maxWhere_B[i],max_EignConfig[j])
        Distance[i] = np.min(DistMatrix[i,:])
    print('Position Error in terms of Distance = ', np.max(Distance))
    

# np.squeeze + .reshape()  ??

#MaxWhere
#print('MaxWhere', MaxWhere)
#MaxWhere = np.squeeze(MaxWhere)


#%% Output to Files

MagFile.write(f'maximal Analytic Force is {AnalyticMax}.\n')
MagFile.write('\n')




print('Maximal aligned Force =', maxAlgnForce, file = MagFile)
WorstAlgnConfig = np.squeeze(transpose(WorstAlgnConfig))
print('Worst aligned Configuration:', WorstAlgnConfig, file = MagFile)
MagFile.write('\n')

print('Maximal EigenForce = ', maxEigenForce, file = MagFile)
WorstEignConfig = np.squeeze(transpose(WorstEignConfig))
print('Worst EigenConfiguration:', WorstEignConfig, file = MagFile)
MagFile.write('\n')


print('Error between max_AnalyticForce and max_eigenforce = ', 
      abs(AnalyticMax - maxEigenForce), file = MagFile)
print('Position Error between max_AnylyticForce and max_eigenforce = ', 
      np.max(Distance), file=MagFile)
MagFile.write('\n')

print('Error between max_eigenforce and max_alignedforce = ', 
      abs(maxEigenForce - maxAlgnForce), file = MagFile)
#MagFile.write('\n')
print('Position Error between max_eigenforce and max_alignedforce = ',
      np.max(DistMatrix), file = MagFile)
MagFile.write('\n')

MagFile.write('\n')
MagFile.write('\n')
print('Points sampled on the unit Sphere: [3 by n matrix] \n', Moment, file = MagFile)








MagFile.close()









        
        
    



#%% Quartic s-Eq for Intersection 

#s = symbols('s', real = True)
#GP = np.array(C*Matrix(FP)*transpose(C)).astype(np.float64)
#GQ = np.array(C*Matrix(FQ)*transpose(C)).astype(np.float64)

#EignQ,EignVecQ = np.linalg.eig(GQ)
#sqrlambQ = (1/2)*matmul(GQ,GQ).trace()
#print('EignQ', EignQ)


#QQ = Matrix(GQ[1,:]/sqrlambQ)
#QPQ = (QQ.T)*GP*QQ
#C = Matrix(EignVecQ)
#PKa =  Matrix([1,0]).T


#if EignQ[0] == 0:
 #   B = [0]   # to be modified later
#elif GQ[1,1] == 0:
 #   B = [1]   # to be modified
#elif EignQ[0]*GQ[1,1] > 0:
 #   B = [2]
  #  PKa = P0/sqrt(abs(GQ[1,1])/(4*sqrlambQ**(3/2)))
   # cs = C*Matrix([(s**2+1)/2, (s**2-1)/2])
    #es = C*Matrix([(-s**2-1)/2, (s**2-1)/2])
#else:
 #   B = [3]
  #  cs = C*Matrix([(s**2-1)/2, (s**2+1)/2])
   # es = C*Matrix([(s**2-1)/2, (-s**2-1)/2])
#print('B = ', B)            
    
#if EignQ[0] != 0:
 #   EqB_1 = (cs.T)*GP*cs - s*((QQ.T)*GP-PKa)*cs - (QPQ-PKa*QQ)*(s**2)
  #  EqB_1 = sympy.simplify(EqB_1)[0,0]
   # Sol1 = sympy.roots(EqB_1, s)
    #print('solution1', Sol1)
    #EqB_2 = (es.T)*GP*es - s*((QQ.T)*GP-PKa)*es - (QPQ-PKa*QQ)*(s**2)
    #EqB_2 = sympy.simplify(EqB_2)[0,0]
    #Sol2 = sympy.roots(EqB_2,s)
    #print('solution2', Sol2)
    



#PQ = PM_assemble(transpose(Q), p, pp)
#Eq_P = simplify(m.T*FP*m - P*m)[0,0] 
#Eq_Q = simplify(m.T*FQ*m - Q*m)[0,0]
#Eq_n = (np.array([nv/norm(nv)])*m)[0,0]

#print('Eq_P = ', Eq_P)
#print('Eq_Q = ', Eq_Q)
#print('Eq_n = ', Eq_n)

#Sol = solve_triangulated([Eq_P, Eq_Q, Eq_n], x, y, z)
#print('solution', Sol)




    
    
    



    
    
   











                             
    
    





