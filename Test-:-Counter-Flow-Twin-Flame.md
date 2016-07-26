

```python
import cantera as ct
import numpy as np

import pylab as plt
%matplotlib inline

#For more delectable plots
import seaborn as sns
```


```python
#Differentiation function for data that has variable grid spacing
#Used here to compute normal strain-rate
def derivative(x, y):
    dydx = np.zeros(y.shape, y.dtype.type)

    dx = np.diff(x)
    dy = np.diff(y)
    dydx[0:-1] = dy/dx

    dydx[-1] = (y[-1] - y[-2])/(x[-1] - x[-2])

    return dydx

def computeStrainRates(oppFlame):
    #Compute the derivative of axial velocity to obtain normal strain rate
    strainRates = derivative(oppFlame.grid, oppFlame.u)

    #Obtain the location of the max. strain rate upstream of the pre-heat zone. This is the characteristic strain rate
    maxStrLocation = abs(strainRates).argmax()
    minVelocityPoint = oppFlame.u[:maxStrLocation].argmin()

    #Characteristic Strain Rate = K
    strainRatePoint = abs(strainRates[:minVelocityPoint]).argmax()
    K = abs(strainRates[strainRatePoint])

    return strainRates, strainRatePoint, K

def computeConsumptionSpeed(oppFlame):

    Tb = max(oppFlame.T)
    Tu = min(oppFlame.T)
    rho_u = max(oppFlame.density)

    integrand = oppFlame.heat_release_rate/oppFlame.cp

    I = np.trapz(integrand, oppFlame.grid)
    Sc = I/(Tb - Tu)/rho_u

    return Sc
```


```python
# This function is called to run the solver
def solveOpposedFlame(oppFlame, massFlux=0.12, loglevel=1,
                      ratio=2, slope=0.3, curve=0.3, prune=0.05):
    """
    Execute this function to run the Oppposed Flow Simulation This function
    takes a CounterFlowTwinPremixedFlame object as the first argument
    """

    oppFlame.reactants.mdot = massFlux
    oppFlame.set_refine_criteria(ratio=ratio, slope=slope, curve=curve, prune=prune)

    oppFlame.show_solution()
    oppFlame.solve(loglevel, auto=True)

    # Compute the strain rate, just before the flame. This is not necessarily the maximum
    # We use the max. strain rate just upstream of the pre-heat zone as this is the strain rate that
    # computations comprare against, like when plotting Su vs. K
    strainRates, strainRatePoint, K = computeStrainRates(oppFlame)

    return np.max(oppFlame.T), K, strainRatePoint
```


```python

# Select the reaction mechanism
gas = ct.Solution('gri30.cti')

# Create a CH4/Air premixed mixture with equivalence ratio=0.75, and at room temperature and pressure

gas.set_equivalence_ratio(0.75, 'CH4', {'O2':1.0, 'N2':3.76})
gas.TP = 300, ct.one_atm

# Set the velocity
axial_velocity = 2.0 # in m/s

# Domain half-width of 2.5 cm, meaning the whole domain is 5 cm wide
width = 0.025

# Done with initial conditions
# Compute the mass flux, as this is what the Flame object requires
massFlux = gas.density * axial_velocity # units kg/m2/s

# Create the flame object
oppFlame = ct.CounterflowTwinPremixedFlame(gas, width=width)

# Set the transport model to mixture-averaged
#oppFlame.transport_model = 'Multi'

# Now run the solver

# The solver returns the peak temperature, strain rate and the point which we
# ascribe to the characteristic strain rate.

# You can plot/see all
# state space variables by calling oppFlame.foo where foo is T, Y[i] or whatever
# The spatial variable (distance in meters) is in oppFlame.grid Thus to plot
# temperature vs distance, use oppFlame.grid and oppFlame.T

(T, K, strainRatePoint) = solveOpposedFlame(oppFlame, massFlux, loglevel=0)

Sc = computeConsumptionSpeed(oppFlame)

print("Peak temperature: {0} K".format(T))
print("Strain Rate: {0} 1/s".format(K))
print("Consumption Speed: {0} cm/s".format(Sc*100))

#Uncomment to save output
#oppFlame.write_csv("premixed_twin_flame.csv", quiet=False)


```

    
    
    >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> reactants <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    
        Mass Flux:        2.268 kg/m^2/s 
        Temperature:        300 K 
        Mass Fractions: 
                          O2      0.2232 
                         CH4     0.04197 
                          N2      0.7348 
    
    
    
    >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> flame <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    
        Pressure:   1.013e+05 Pa
    
    -------------------------------------------------------------------------------
              z           u           V           T      lambda          H2 
    -------------------------------------------------------------------------------
              0           2           0         300           0           0 
          0.005         1.6          32         300           0           0 
           0.01         1.2          64         300           0    2.06e-21 
         0.0125           1          80        1110           0   3.711e-06 
          0.015         0.8          96        1920           0   7.422e-06 
           0.02         0.4         128        1920           0   7.422e-06 
          0.025           0         160        1920           0   7.422e-06 
    
    -------------------------------------------------------------------------------
              z           H           O          O2          OH         H2O 
    -------------------------------------------------------------------------------
              0           0           0      0.2232           0           0 
          0.005           0           0      0.2232           0           0 
           0.01   9.354e-23   1.216e-20      0.2232   1.907e-19   2.604e-17 
         0.0125   1.685e-07   2.191e-05      0.1386   0.0003435     0.04691 
          0.015    3.37e-07   4.382e-05     0.05403   0.0006871     0.09382 
           0.02    3.37e-07   4.382e-05     0.05403   0.0006871     0.09382 
          0.025    3.37e-07   4.382e-05     0.05403   0.0006871     0.09382 
    
    -------------------------------------------------------------------------------
              z         HO2        H2O2           C          CH         CH2 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   2.619e-22   1.513e-23   1.528e-38   1.236e-39   4.048e-39 
         0.0125   4.718e-07   2.725e-08   2.753e-23   2.226e-24   7.292e-24 
          0.015   9.435e-07    5.45e-08   5.506e-23   4.452e-24   1.458e-23 
           0.02   9.435e-07    5.45e-08   5.506e-23   4.452e-24   1.458e-23 
          0.025   9.435e-07    5.45e-08   5.506e-23   4.452e-24   1.458e-23 
    
    -------------------------------------------------------------------------------
              z      CH2(S)         CH3         CH4          CO         CO2 
    -------------------------------------------------------------------------------
              0           0           0     0.04197           0           0 
          0.005           0           0     0.04197           0           0 
           0.01   1.788e-40   3.885e-38     0.04197   6.135e-20   3.186e-17 
         0.0125    3.22e-25   6.999e-23     0.02098   0.0001105     0.05739 
          0.015   6.441e-25     1.4e-22           0   0.0002211      0.1148 
           0.02   6.441e-25     1.4e-22   8.264e-23   0.0002211      0.1148 
          0.025   6.441e-25     1.4e-22   8.264e-23   0.0002211      0.1148 
    
    -------------------------------------------------------------------------------
              z         HCO        CH2O       CH2OH        CH3O       CH3OH 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   2.588e-28   2.804e-30    6.75e-37   8.315e-39   5.227e-38 
         0.0125   4.662e-13   5.052e-15   1.216e-21   1.498e-23   9.416e-23 
          0.015   9.324e-13    1.01e-14   2.432e-21   2.996e-23   1.883e-22 
           0.02   9.324e-13    1.01e-14   2.432e-21   2.996e-23   1.883e-22 
          0.025   9.324e-13    1.01e-14   2.432e-21   2.996e-23   1.883e-22 
    
    -------------------------------------------------------------------------------
              z         C2H        C2H2        C2H3        C2H4        C2H5 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   9.354e-48   7.624e-45   5.836e-51   9.138e-51   1.002e-56 
         0.0125   1.685e-32   1.373e-29   1.051e-35   1.646e-35   1.805e-41 
          0.015    3.37e-32   2.747e-29   2.103e-35   3.292e-35    3.61e-41 
           0.02    3.37e-32   2.747e-29   2.103e-35   3.292e-35    3.61e-41 
          0.025    3.37e-32   2.747e-29   2.103e-35   3.292e-35    3.61e-41 
    
    -------------------------------------------------------------------------------
              z        C2H6        HCCO       CH2CO       HCCOH           N 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   7.332e-58     2.1e-41   3.353e-41    1.05e-44   3.232e-26 
         0.0125   1.321e-42   3.783e-26    6.04e-26   1.892e-29   5.822e-11 
          0.015   2.641e-42   7.567e-26   1.208e-25   3.785e-29   1.164e-10 
           0.02   2.641e-42   7.567e-26   1.208e-25   3.785e-29   1.164e-10 
          0.025   2.641e-42   7.567e-26   1.208e-25   3.785e-29   1.164e-10 
    
    -------------------------------------------------------------------------------
              z          NH         NH2         NH3         NNH          NO 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   2.797e-27   8.651e-28   3.559e-27   4.476e-27   8.318e-19 
         0.0125   5.038e-12   1.559e-12   6.411e-12   8.062e-12    0.001498 
          0.015   1.008e-11   3.117e-12   1.282e-11   1.612e-11    0.002997 
           0.02   1.008e-11   3.117e-12   1.282e-11   1.612e-11    0.002997 
          0.025   1.008e-11   3.117e-12   1.282e-11   1.612e-11    0.002997 
    
    -------------------------------------------------------------------------------
              z         NO2         N2O         HNO          CN         HCN 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   1.205e-21   6.697e-23   2.279e-24   1.185e-33   8.215e-31 
         0.0125    2.17e-06   1.206e-07   4.106e-09   2.135e-18    1.48e-15 
          0.015   4.341e-06   2.413e-07   8.212e-09   4.269e-18    2.96e-15 
           0.02   4.341e-06   2.413e-07   8.212e-09   4.269e-18    2.96e-15 
          0.025   4.341e-06   2.413e-07   8.212e-09   4.269e-18    2.96e-15 
    
    -------------------------------------------------------------------------------
              z        H2CN        HCNN        HCNO        HOCN        HNCO 
    -------------------------------------------------------------------------------
              0           0           0           0           0           0 
          0.005           0           0           0           0           0 
           0.01   1.546e-38   4.735e-42   1.504e-35   8.599e-31    7.04e-28 
         0.0125   2.785e-23    8.53e-27    2.71e-20   1.549e-15   1.268e-12 
          0.015    5.57e-23   1.706e-26    5.42e-20   3.098e-15   2.536e-12 
           0.02    5.57e-23   1.706e-26    5.42e-20   3.098e-15   2.536e-12 
          0.025    5.57e-23   1.706e-26    5.42e-20   3.098e-15   2.536e-12 
    
    -------------------------------------------------------------------------------
              z         NCO          N2          AR        C3H7        C3H8 
    -------------------------------------------------------------------------------
              0           0      0.7348           0           0           0 
          0.005           0      0.7348           0           0           0 
           0.01   1.842e-29      0.7348           0   6.242e-76   4.325e-77 
         0.0125   3.319e-14      0.7341           0   1.125e-60   7.791e-62 
          0.015   6.638e-14      0.7334           0   2.249e-60   1.558e-61 
           0.02   6.638e-14      0.7334           0   2.249e-60   1.558e-61 
          0.025   6.638e-14      0.7334           0   2.249e-60   1.558e-61 
    
    -------------------------------------------------------------------------------
              z      CH2CHO      CH3CHO 
    -------------------------------------------------------------------------------
              0           0           0 
          0.005           0           0 
           0.01   1.343e-47   2.414e-48 
         0.0125    2.42e-32   4.349e-33 
          0.015    4.84e-32   8.698e-33 
           0.02    4.84e-32   8.698e-33 
          0.025    4.84e-32   8.698e-33 
    
    
    >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> products <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    
    
    -------------------------------------------------------------------------------
              z       dummy 
    -------------------------------------------------------------------------------
              0           0 
    Peak temperature: 1920.4572531 K
    Strain Rate: 163.630559109 1/s
    Consumption Speed: 20.800693011 cm/s



```python
plt.figure(figsize=(8,6))

#Axial Velocity Plot
plt.subplot(1,2,1)
plt.plot(oppFlame.grid, oppFlame.u,'o')
plt.xlabel('Distance (m)')
plt.ylabel('Axial Velocity (m/s)')

#Identify the point where the strain rate is calculated 
plt.plot(oppFlame.grid[strainRatePoint], oppFlame.u[strainRatePoint],'s')
plt.annotate('Strain-Rate point', xy=(oppFlame.grid[strainRatePoint], oppFlame.u[strainRatePoint]), xytext=(0,0), arrowprops=dict(arrowstyle='->'))

#Temperature Plot
plt.subplot(1,2,2)
plt.plot(oppFlame.grid, oppFlame.T,'s')
plt.xlabel('Distance (m)')
plt.ylabel('Temperature (K)')

plt.tight_layout()
plt.show()
```


![png](output_4_0.png)



```python

```

