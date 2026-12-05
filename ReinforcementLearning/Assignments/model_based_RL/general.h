#pragma once

#ifndef General_H
#define General_H

#include <bits/stdc++.h>

//_______________________________________________________________________________
// maximum of two numbers
//_______________________________________________________________________________
template <class Type> Type max(Type a, Type b)
{
	return (a > b ? a : b);
}

//_______________________________________________________________________________
// Allocate in 1D contiguous memory locations.
//_______________________________________________________________________________
template <class Type> void allocate_memory(Type *&m, int d1)
{
    m = new (std::nothrow) Type [d1];
    
    if (m == 0)
	{
        std::cout << "Error: Memory can not be allocated!" << std::endl;
		exit(1);
    }
	
    for (int i{}; i < d1; ++i)
        m[i] = (Type)(0.0);
}

//_______________________________________________________________________________
// Allocate in 2D contiguous memory locations.
//_______________________________________________________________________________
template <class Type> void allocate_memory(Type **&m, int d1, int d2)
{
    m = new (std::nothrow) Type* [d1];
    
    if (m == 0)
	{
        std::cout << "Error: Memory can not be allocated!" << std::endl;
		exit(1);
    }
    
    m[0] = new (std::nothrow) Type [d1*d2];
    
    if (m[0] == 0)
	{
        std::cout << "Error: Memory can not be allocated!" << std::endl;
		exit(1);
    }
    
    for (int i{}; i < d1; ++i)
        m[i] = &(m[0][d2*i]);
    
    for (int i{}; i < d1; ++i)
        for (int j{}; j < d2; ++j)
            m[i][j] = (Type)(0.0);
}

//_______________________________________________________________________________
// Allocate in 4D contiguous memory locations.
//_______________________________________________________________________________
template <class Type> void allocate_memory(Type ****&m, int d1, int d2, int d3, int d4)
{
    m = new (std::nothrow) Type*** [d1];
    
    if (m == 0)
	{
        std::cout << "Error: Memory can not be allocated!" << std::endl;
		exit(1);
    }
    
    for (int i{}; i < d1; ++i)
    {
        m[i] = new (std::nothrow) Type** [d2];
        
        if (m[i] == 0)
		{
		    std::cout << "Error: Memory can not be allocated!" << std::endl;
			exit(1);
		}

        for (int j{}; j < d2; ++j)
        {
            m[i][j] = new (std::nothrow) Type* [d3];
            
            if (m[i][j] == 0)
			{
				std::cout << "Error: Memory can not be allocated!" << std::endl;
				exit(1);
			}
        }
    }
    
    m[0][0][0] = new (std::nothrow) Type [d1*d2*d3*d4];
    
    if (m[0][0][0] == 0)
	{
        std::cout << "Error: Memory can not be allocated!" << std::endl;
		exit(1);
    }
    
    for (int i{}; i < d1; ++i)
        for (int j{}; j < d2; ++j)
            for (int k{}; k < d3; ++k)
                m[i][j][k] = &(m[0][0][0][i*d2*d3*d4 + j*d3*d4 + k*d4]);
    
    for (int i{}; i < d1; ++i)
        for (int j{}; j < d2; ++j)
            for (int k{}; k < d3; ++k)
                for (int l{}; l < d4; ++l)
                    m[i][j][k][l] = (Type)(0.0);
}

//_______________________________________________________________________________
// Deallocate 1D array
//_______________________________________________________________________________
template <class Type> void deallocate_memory(Type *&m, int d1)
{
    delete [] m;
    
    m = nullptr;
}

//_______________________________________________________________________________
// Deallocate 2D array
//_______________________________________________________________________________
template <class Type> void deallocate_memory(Type **&m, int d1, int d2)
{
    delete [] m[0];
    
    delete [] m;
    
    m = nullptr;
}

//_______________________________________________________________________________
// Deallocate 4D array
//_______________________________________________________________________________
template <class Type> void deallocate_memory(Type ****&m, int d1, int d2, int d3, int d4)
{
    delete [] m[0][0][0];
    
    for (int i{}; i < d1; ++i)
    {
        for (int j{}; j < d2; ++j)
            delete [] m[i][j];
        
        delete [] m[i];
    }
    
    delete [] m;
    
    m = nullptr;
}

//_______________________________________________________________________________
// This program picks a random integer number from the set {0, 1, ..., (n-1)}
//_______________________________________________________________________________
unsigned int random_integer(unsigned int n)
{
    return rand() % n;
}

//_______________________________________________________________________________
// This program generates a random number between 0.0 and 1.0
//_______________________________________________________________________________
double random_number()
{
    return (double)rand()/((double) RAND_MAX);
}

//_______________________________________________________________________________
// This program picks a random element from any list where probability densities 
// of n elements are given.
//_______________________________________________________________________________
unsigned int random_choice(double *p, unsigned int n)
{
	// cumulative distribution function
	double *cdf, r = random_number();
	
	allocate_memory(cdf,n+1);
	
	cdf[0] = 0.0;
	
	for (unsigned int i = 0; i < n; ++i)
		cdf[i+1] = cdf[i] + p[i];
	
	if (cdf[n] != 1.0)
	{
		std::cout << "Error: sum of probability densities has to be 1!" << std::endl;
		exit(1);
	}
	
	unsigned int index;
	
	for (index = 0; index < n; ++index)
		if ((r >= cdf[index]) && (r <= cdf[index+1]))
			break;
	
	deallocate_memory(cdf,n+1);
	
	return index;
}
#endif
