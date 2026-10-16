#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  3 11:49:37 2025

@author: svend
"""

import os
import numpy as np
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed

import scipy.interpolate
from scipy.optimize import nnls
from scipy.optimize import curve_fit
from scipy.special import erf
from scipy.special import gammainc

import matplotlib.pyplot as plt


#solution to standard-1-tissue-compartment
def s1tm(t,k2):
    
    model = np.exp(-k2*t)
   
    return(model)
  
# cumulative normal distribution
def cdf(t, mu, sigma, dist):
    
    if (dist == 'gaussian'):
        # normalize cdf(0,mu,sigma) = 1
        norm = 0.5*(1-erf((0 - mu) / (sigma * np.sqrt(2)))) 
        
        f = 0.5*(1-erf((t - mu) / (sigma * np.sqrt(2))))/norm
    
    if (dist == 'poisson'):
        sigma = mu
        # normalize cdf(0,mu,sigma) = 1
        norm = 0.5*(1-erf((0 - mu) / (sigma * np.sqrt(2))))        
        f = 0.5*(1-erf((t - mu) / (sigma * np.sqrt(2))))/norm    
    
    if (dist == 'gamma'):
        t = np.asarray(t)         
        f = 1-gammainc(mu, t / sigma)  
   
    if (dist == 'fermi'):
        t = np.asarray(t)         
        f = fermi(t,mu,sigma)
    
    return  f


def gamma_cdf(t, alpha, beta):
    t = np.asarray(t)
    
    #normalize gammainc(alpha,0/beta) = 0   
    return 1-gammainc(alpha, t / beta)


def fermi(t,t1,b):
    
    return  (1+np.exp(-t1/b))/(1+np.exp((t-t1)/b))  


# efflux function
def efflux(t,k2):
    
    return k2*np.exp(-k2*t) 


# --- Convolution helper ---
def convolve(t, h1, h2):
    """
    Discrete convolution of h1 and h2 on time grid t.
    Returns array of length len(t), scaled by dt.
    """
    dt = t[1] - t[0]
    conv = np.convolve(h1, h2, mode="full")[:len(t)] * dt
    return conv


# K1 depended components
def K_conv(t,t_shifted,idif, k2,Tc,Td,dist):
    
    h1 = efflux(t, k2)
    h2 = cdf(t,Tc,Td,dist)
    # convolve efflux and cumulative distribution function
    h3=convolve(t,h1,h2)
    
    h4 = s1tm(t,k2)   
    h5= idif(t_shifted)
    # convolve efflux and s1tm with idif
    return convolve(t,h5,h3+h4)

# Flow/perfusion depended components    
def F_conv(t,t_shifted, idif,Tc,Td,dist):
    
    h1 = idif(t_shifted)
    h2 = cdf(t,Tc,Td,dist)  
    
    return convolve(t, h1, h2)
  


def fit_kf_for_many_tau(t_data, y_data, idif, k2,Tc,Td, tau_vals,dist):
   
    """
    For each tau value, compute F,K, solve linear system for f,k across all measurements.
    Returns:
        k_all, f_all: arrays shape [M, len(tau_vals)]
        sse: array shape [M, len(tau_vals)]      
    """
   
    M = y_data.shape[0]  # number of measurements
    k_all = np.zeros((M, len(tau_vals)))
    f_all = np.zeros((M, len(tau_vals)))
    sse = np.zeros((M, len(tau_vals)))

    for j, tau in enumerate(tau_vals):
        t_shifted = np.clip(t_data - tau, 0, None)
        K = K_conv(t_data,t_shifted, idif, k2, Tc,Td,dist)
        F = F_conv(t_data,t_shifted, idif, Tc, Td,dist)
        X = np.vstack([K, F]).T  # design matrix

        for m in range(M):
            y = y_data[m]                      
            # nnls implementation
            coeffs, rnorm = nnls(X,y)
            k, f = coeffs
            k_all[m, j], f_all[m, j] = k, f
            sse[m, j] = rnorm**2

    return k_all, f_all, sse
   


# --- Worker function for parallel jobs ---
def evaluate_params_variable_delay(args):
    t_data, y_data, idif, k2, Tc,Td, tau_vals = args
    k_all, f_all, sse = fit_kf_for_many_tau(t_data, y_data,idif, k2, Tc,Td, tau_vals,dist)
   
    results = []
    for m in range(y_data.shape[0]):  # each measurement           
        best_idx = np.argmin(sse[m, :])
        tau_best = tau_vals[best_idx]
        results.append({
            "measurement": m+1,
            "k2": k2,
            "Tc": Tc,
            "Td": Td,
            "tau": tau_best,
            "sse": sse[m, best_idx],           
            "K1": k_all[m, best_idx],
            "P": f_all[m, best_idx],
       })
    return results

# --- Parallel hybrid grid search ---
def hybrid_grid_fit_parallel(t_data, y_data, idif,k2_vals, Tc_vals,Td_vals, tau_vals,dist, n_jobs=None):
    t_data = np.asarray(t_data)
    y_data = np.atleast_2d(y_data)  
    param_grid = [
        (k2, Tc, Td)
        for k2,Tc, Td in itertools.product(k2_vals,  Tc_vals,Td_vals)       
    ]
    
    all_results = []

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = [
            executor.submit(evaluate_params_variable_delay, (t_data, y_data, idif, k2, Tc, Td, tau_vals))
            for (k2,Tc,Td) in param_grid
        ]

        for future in as_completed(futures):
            all_results.extend(future.result())
           
   
    # For each measurement, keep the best row
    best_per_measurement = []
    for m in range(y_data.shape[0]):
        subset = [r for r in all_results if r["measurement"] == m+1]
        best_row = min(subset, key=lambda r: r["sse"])
        best_per_measurement.append(best_row)

    return best_per_measurement       

def hybrid_grid_fit(t_data, y_data, idif, k2_vals, Tc_vals, Td_vals, tau_vals,dist):
    t_data = np.asarray(t_data)
    y_data = np.atleast_2d(y_data)
    all_results = []
    for k2, k3, Tc, Td in itertools.product(k2_vals, k3_vals, Tc_vals, Td_vals):
        results = evaluate_params_variable_delay((t_data, y_data, idif, k2, Tc, Td, tau_vals,dist))
        all_results.extend(results)

    best_per_measurement = []
    for m in range(y_data.shape[0]):
        subset = [r for r in all_results if r["measurement"] == m + 1]
        best_per_measurement.append(min(subset, key=lambda r: r["sse"]))

    return best_per_measurement



# --- Example usage ---
if __name__ == "__main__":
        
    dist= 'gaussian'
    # dist= 'poisson'
    # dist= 'fermi'
    # dist= 'gamma'
    # read idif from file
    idif_file = os.path.join('idif.csv')
    idif = np.loadtxt(idif_file)[1]  
    
    # time list
    t_data = np.loadtxt(idif_file)[0]
       
    #upsample to 1 sec spacing for all time points
    #t_hres= list(range(int(t_data[-1])+1))  
    t_hres = np.arange(int(t_data[-1])+1, dtype=float)
    idif_fit = scipy.interpolate.interp1d(t_data,idif,bounds_error=False, fill_value=(idif[0],idif[-1]))  
    idif_hres = idif_fit(t_hres)      

    #load TAC     
    tac_file = os.path.join('brain.csv')
    tac = np.loadtxt(tac_file)[1]   
    #upsample to 1 sec spacing...
    tac_fit = scipy.interpolate.interp1d(t_data, tac, bounds_error=False, fill_value=(tac[0],tac[-1]))         
    tac_hres = tac_fit(t_hres)      

    k2_params=(0.05/60,3.0/60,100)
    Tc_params=(1.0, 10.0, 0.25) 
    Td_params=(1.25,10.0, 0.25) 
    tau_params=(-1.25,3.5,0.25)
  
    k2_vals = np.logspace(np.log10(k2_params[0]), np.log10(k2_params[1]), k2_params[2])
    Tc_vals = np.arange(Tc_params[0],Tc_params[1],Tc_params[2]) 
    Td_vals = np.arange(Td_params[0],Td_params[1],Td_params[2])  
    tau_vals = np.arange(tau_params[0],tau_params[1],tau_params[2])
    
    
    # best_result = hybrid_grid_fit(t_hres,tac_hres, idif_fit,
    #                                k2_vals, k3_vals, Tc_vals,Td_vals,
    #                              tau_vals)
    best_result = hybrid_grid_fit_parallel(t_hres,tac_hres, idif_fit,
                                   k2_vals, Tc_vals,Td_vals,
                                 tau_vals,dist,n_jobs=None)
             
    
    for el in best_result:                         
        K1,Perf,delay = el['K1'], el['P'], el['tau']
        
        k2,Tsd,Tc = el['k2'],el['Td'],el['Tc']
       
        # Shifted time axis for delay
        t_shifted = t_hres - delay
        t_shifted[t_shifted < 0] = 0  
       
        best_fit = K1*K_conv(t_hres,t_shifted,idif_fit,k2,Tc,Tsd,dist)+Perf*F_conv(t_hres,t_shifted,idif_fit,Tc, Tsd,dist)
                    
        # Plot results
        plt.figure(figsize=(8,5))
        plt.scatter(t_data, tac, s=10, label="Measured data")
        plt.plot(t_hres, best_fit, 'r-', label="Fit " +dist+" distribution")
        plt.legend()
  