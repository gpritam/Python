//________________________________________________________________________________________________
// Developed by: Dr. Pritam Giri
// Hyderabad
// 19.01.2025
//________________________________________________________________________________________________

#include "general.h"

using namespace std::chrono;

const unsigned int map_static[19][32] = {{0,0,0,0,0,0,3,3,3,3,3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0,0,3,0,0,0,0},
{0,0,0,0,0,0,3,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,3,0,3,0,3,0,0},
{0,0,0,0,0,0,3,0,3,3,3,3,3,0,0,0,0,3,0,0,0,0,0,0,0,3,0,0,0,3,0,0},
{0,0,0,0,0,0,3,0,0,0,0,0,3,0,0,3,3,3,0,0,0,0,0,0,0,3,3,3,3,3,0,0},
{0,0,0,0,0,0,3,3,3,3,3,0,3,0,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,0,0,3,3,3,3,3,0,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,3,3,3,0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,3,0,3,0,0,3,0,3,3,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,3,0,3,3,3,3,0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,3,3,3,3,3,3,3,3,3,0,0,3,3,3,3,3,0,0,0,0,0,0,3,0,0},
{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,3,3,3,3,3,0,0,0,3,3,3,3,0,0},
{3,3,3,3,0,3,3,3,3,3,3,3,3,3,0,3,0,0,3,3,3,3,3,0,0,0,3,0,0,0,0,0},
{3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,2,2,3,3,3,3,3,0,0,0,3,0,0,0,0,0},
{3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,0,0,3,3,3,3,3,0,0,0,3,0,0,1,0,0},
{3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,0,0,3,3,3,3,3,0,0,0,3,0,0,0,0,0},
{3,3,0,3,3,0,3,3,3,0,3,3,3,3,3,3,0,0,0,0,0,0,0,0,0,0,3,3,3,3,3,0},
{0,0,0,0,0,0,0,3,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
{0,0,2,0,0,0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,0,0,0,0,0}};

#define POLICY_ITERATION
//#define VALUE_ITERATION
//#define Q_ITERATION

const unsigned int nx = 19, ny = 32, ns = nx * ny, na = 4, ne = 500;

unsigned int **map = nullptr;

void plot_policy_value_reward ( unsigned int **map, 
								unsigned int **policy, 
								double **reward, 
								double **value, 
								const unsigned int nx, 
								const unsigned int ny);

//________________________________________________________________________________________________
// 
//________________________________________________________________________________________________
unsigned int transition_model ( unsigned int i, 
								unsigned int j, 
								unsigned int k, 
								unsigned int l )
{
	if ( (i >= nx) || (j >= ny) )
	{
		std::cout << "Error: indices should not exceed gridworld size!" << std::endl;
		exit(1);
	}
	
	if ( (k >= 4) || (l >= 6) )
	{
		std::cout << "Error: index is out of bound!" << std::endl;
		exit(1);
	}
	
	// action: move left
	if (k == 0)	
	{
		switch (l)
		{
			// front probable transition state with probability (1.0-random_rate)
		case 0:
			return i;
			break;
			
		case 1:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? j : (j == 0 ? j : (map[i][j-1] == 1 ? j : j-1)));
			break;
			
			// left probable transition state with probability 0.5*random_rate
		case 2:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? i : (i == nx-1 ? i : (map[i+1][j] == 1 ? i : i+1)));
			break;
			
		case 3:
			return j;
			break;
			
			// right probable transition state with probability 0.5*random_rate
		case 4:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? i : (i == 0 ? i : (map[i-1][j] == 1 ? i : i-1)));
			break;
			
		default:
			return j;
			break;
		}
	}
	// action: move down
	else if (k == 1)
	{
		switch (l)
		{
			// front probable transition state with probability (1.0-random_rate)
		case 0:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? i : (i == nx-1 ? i : (map[i+1][j] == 1 ? i : i+1)));
			break;
			
		case 1:
			return j;
			break;
			
			// left probable transition state with probability 0.5*random_rate
		case 2:
			return i;
			break;
			
		case 3:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? j : (j == ny-1 ? j : (map[i][j+1] == 1 ? j : j+1)));
			break;
			
			// right probable transition state with probability 0.5*random_rate
		case 4:
			return i;
			break;
			
		default:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? j : (j == 0 ? j : (map[i][j-1] == 1 ? j : j-1)));
			break;
		}
	}
	// action: move right
	else if (k == 2)
	{
		switch (l)
		{
			// front probable transition state with probability (1.0-random_rate)
		case 0:
			return i;
			break;
		
		case 1:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? j : (j == ny-1 ? j : (map[i][j+1] == 1 ? j : j+1)));
			break;
			
			// left probable transition state with probability 0.5*random_rate
		case 2:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? i : (i == nx-1 ? i : (map[i+1][j] == 1 ? i : i+1)));
			break;
			
		case 3:
			return j;
			break;
			
			// right probable transition state with probability 0.5*random_rate
		case 4:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? i : (i == 0 ? i : (map[i-1][j] == 1 ? i : i-1)));
			break;
			
		default:
			return j;
			break;
		}
	}
	// action: move up
	else
	{
		switch (l)
		{
			// front probable transition state with probability (1.0-random_rate)
		case 0:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? i : (i == 0 ? i : (map[i-1][j] == 1 ? i : i-1)));
			break;
		
		case 1:
			return j;
			break;
			
			// left probable transition state with probability 0.5*random_rate
		case 2:
			return i;
			break;
			
		case 3:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? j : (j == ny-1 ? j : (map[i][j+1] == 1 ? j : j+1)));
			break;
			
			// right probable transition state with probability 0.5*random_rate
		case 4:
			return i;
			break;
			
		default:
			return (((map[i][j] != 0) && (map[i][j] != 3)) ? j : (j == 0 ? j : (map[i][j-1] == 1 ? j : j-1)));
			break;
		}
	}
}

//________________________________________________________________________________________________
// Model-based Reinforcement Learning
//________________________________________________________________________________________________
int main()
{
	// nx : number of states along x-axis
	// ny : number of states along y-axis
	// ns : total number of states
	// na : maximum possible actions at each state
	// ne : number of epochs
	
	// map     : nx x ny
	// reward  : nx x ny
	// policy  : nx x ny
	// value   : nx x ny
	// transition_model : this is a 2D array (nx x ny) of structures.
	
	// interpretation of map elements
	// 0 : frozen tile (may be a starting state as well) (reward : -0.04)
	// 1 : a tile with a whole (reward : -10)
	// 2 : goal tile (reward : 10.0)
	// 3 : broken tile (reward : -2.5)
	
	// action space
	// 0 : move left
	// 1 : move down
	// 2 : move right
	// 3 : move up
	
	// gamma : discount factor
	// random_rate : 
	
	const double gamma = 0.9, random_rate = 0.2, tolerance = 1.0e-5;
	
	unsigned int **policy = nullptr;
	double **reward = nullptr, **value = nullptr;
	
	allocate_memory(map,nx,ny);
	allocate_memory(policy,nx,ny);
	allocate_memory(reward,nx,ny);
	allocate_memory(value,nx,ny);
	
	// given map (gridworld environment)
	for (unsigned int i = 0; i < nx; ++i)
		for (unsigned int j = 0; j < ny; ++j)
			map[i][j] = (map_static[i][j] == 0 ? 0 : (map_static[i][j] == 1 ? 2 : (map_static[i][j] == 2 ? 3 : 1)));

	// retrieve 'reward' matrix
	for (unsigned int i = 0; i < nx; ++i)
		for (unsigned int j = 0; j < ny; ++j)
			reward[i][j] = (map[i][j] == 3 ? -2.5 : (map[i][j] == 2 ? 10.0 : (map[i][j] == -10.0 ? : -0.04)));
	
	// initialize 'value' matrix with all zero elements
	for (unsigned int i = 0; i < nx; ++i)
		for (unsigned int j = 0; j < ny; ++j)
			value[i][j] = 0.0;
	
	// initialize 'policy' matrix randomly
	for (unsigned int i = 0; i < nx; ++i)
		for (unsigned int j = 0; j < ny; ++j)
			policy[i][j] = random_integer(na); // picks a random integer from set {0, 1, ..., (na-1)}
	
	// print 'transition_model'
	for (unsigned int i = 0; i < nx; ++i)
	{
		for (unsigned int j = 0; j < ny; ++j)
		{
			std::cout << "State: (" << i << ", " << j << ") :" << std::endl;
			
			for (unsigned int k = 0; k < na; ++k)
				std::cout << "\tAction: " << k << " -> " 
						  << "(" << transition_model(i,j,k,0) << ", " << transition_model(i,j,k,1) << ") "
						  << "(" << transition_model(i,j,k,2) << ", " << transition_model(i,j,k,3) << ") " 
						  << "(" << transition_model(i,j,k,4) << ", " << transition_model(i,j,k,5) << ") " << std::endl;
		}
	}
	
    auto start = high_resolution_clock::now();
	
	#ifdef POLICY_ITERATION
	// policy iteration
	std::cout << std::endl << "Policy iteration is starting..." << std::endl << std::endl;
	
	unsigned int epoch = 0, ia, ja, il, jl, ir, jr;
	
	while (epoch < ne)
	{
		// policy evaluation
		unsigned int policy_evaluation_count = 0;
		
		while (policy_evaluation_count < 250)
		{
			double max_value_change = 0.0;
			
			for (unsigned int i = 0; i < nx; ++i)
			{
				for (unsigned int j = 0; j < ny; ++j)
				{
					double value_old = value[i][j];
					
					unsigned int action = policy[i][j];
					
					ia = transition_model(i,j,action,0);
					ja = transition_model(i,j,action,1);
					il = transition_model(i,j,action,2);
					jl = transition_model(i,j,action,3);
					ir = transition_model(i,j,action,4);
					jr = transition_model(i,j,action,5);
					
					value[i][j] = reward[i][j] + gamma*((1.0-random_rate)*value[ia][ja] + 0.5*random_rate*(value[il][jl] + value[ir][jr]));
					
					max_value_change = max(max_value_change,fabs(value_old-value[i][j]));
				}
			}
			
			policy_evaluation_count++;
			
			if (max_value_change < 1e-3)
				break;
		}
		
		// policy improvement
		unsigned int policy_improvement_count = 0;
		double value_max, temp;
		
		for (unsigned int i = 0; i < nx; ++i)
		{
			for (unsigned int j = 0; j < ny; ++j)
			{
				unsigned int action_old = policy[i][j];
				
				unsigned int action_new = 0;
				
				ia = transition_model(i,j,0,0);
				ja = transition_model(i,j,0,1);
				il = transition_model(i,j,0,2);
				jl = transition_model(i,j,0,3);
				ir = transition_model(i,j,0,4);
				jr = transition_model(i,j,0,5);
				
				value_max = (1.0-random_rate)*value[ia][ja] + 0.5*random_rate*(value[il][jl] + value[ir][jr]);
				
				for (unsigned int k = 1; k < na; ++k)
				{
					ia = transition_model(i,j,k,0);
					ja = transition_model(i,j,k,1);
					il = transition_model(i,j,k,2);
					jl = transition_model(i,j,k,3);
					ir = transition_model(i,j,k,4);
					jr = transition_model(i,j,k,5);
					
					temp = (1.0-random_rate)*value[ia][ja] + 0.5*random_rate*(value[il][jl] + value[ir][jr]);
					
					if (value_max < temp)
					{
						value_max = temp;
						action_new = k;
					}
				}
				
				if (action_new != action_old)
				{
					policy[i][j] = action_new;
					policy_improvement_count++;
				}
			}
		}
		
		epoch++;
		
		std::cout << "epoch: " << epoch << ",\t policy evaluation count: " << policy_evaluation_count << ",\tpolicy improvement count: " << policy_improvement_count << std::endl;
		
		if (policy_improvement_count == 0)
			break;
	}
	#endif
	
	#ifdef VALUE_ITERATION
	// value iteration
	std::cout << std::endl << "Value iteration is starting..." << std::endl << std::endl;
	
	// Compute value function
	unsigned int epoch = 0, ia, ja, il, jl, ir, jr;
	
	double delta, value_max;
	
	do
	{
		delta = 0.0;
		
		for (unsigned int i = 0; i < nx; ++i)
		{
			for (unsigned int j = 0; j < ny; ++j)
			{
				ia = transition_model(i,j,0,0);
				ja = transition_model(i,j,0,1);
				il = transition_model(i,j,0,2);
				jl = transition_model(i,j,0,3);
				ir = transition_model(i,j,0,4);
				jr = transition_model(i,j,0,5);
				
				value_max = reward[i][j] + gamma*((1.0-random_rate)*value[ia][ja] + 0.5*random_rate*(value[il][jl] + value[ir][jr]));
				
				for (unsigned int k = 1; k < na; ++k)
				{
					ia = transition_model(i,j,k,0);
					ja = transition_model(i,j,k,1);
					il = transition_model(i,j,k,2);
					jl = transition_model(i,j,k,3);
					ir = transition_model(i,j,k,4);
					jr = transition_model(i,j,k,5);
					
					value_max = max(value_max, reward[i][j] + gamma*((1.0-random_rate)*value[ia][ja] + 0.5*random_rate*(value[il][jl] + value[ir][jr])));
				}
				
				delta = max(delta, fabs(value_max - value[i][j]));
				value[i][j] = value_max;
			}
		}
		
		epoch++;
		
		std::cout << "epoch: " << epoch << ",\t delta: " << delta << std::endl;
	} while (delta > tolerance);
	
	// Compute optimal policy
	double value_k;
	
	unsigned int action;
	
	for (unsigned int i = 0; i < nx; ++i)
	{
		for (unsigned int j = 0; j < ny; ++j)
		{
			for (unsigned int k = 0; k < na; ++k)
			{
				ia = transition_model(i,j,k,0);
				ja = transition_model(i,j,k,1);
				il = transition_model(i,j,k,2);
				jl = transition_model(i,j,k,3);
				ir = transition_model(i,j,k,4);
				jr = transition_model(i,j,k,5);
				
				value_k = reward[i][j] + gamma*((1.0-random_rate)*value[ia][ja] + 0.5*random_rate*(value[il][jl] + value[ir][jr]));
				
				if (k == 0)
				{
					value_max = value_k;
					action = k;
				}
				else
				{
					if (value_k > value_max)
					{
						value_max = value_k;
						action = k;
					}
				}
			}
			
			policy[i][j] = action;
		}
	}
	#endif
	

	#ifdef Q_ITERATION
	// Q-iteration

	#endif
	
    auto stop = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(stop - start);
    std::cout << std::endl << "Total time elapsed : " << duration.count() << " microseconds." << std::endl << std::endl;
	
	// random policy execution
	const unsigned int n = 400, bin = 15;
	const unsigned int i_start = 0, j_start = 0;
	
	double *xc, *nc, *rewards, *p, total_reward;
	
	allocate_memory(rewards,n);
	allocate_memory(xc,bin);
	allocate_memory(nc,bin);
	
	allocate_memory(p,3);
	
	p[0] = 1.0-random_rate;
	p[1] = 0.5*random_rate;
	p[2] = 0.5*random_rate;
	
	std::cout << std::endl << "Random execution of policy has started..." << std::endl << std::endl;
	
	unsigned int game_number = 0, max_move = 500, total_move = 0, count_move, i_next, j_next, i, j, index;
	
	while (game_number < n)
	{
		// play a single game
		count_move = 0;
		
		i = i_start;
		j = j_start;
		unsigned int action = policy[i][j];
		total_reward = reward[i][j];
		
		while (count_move < max_move)
		{
			index = random_choice(p,3);
			
			i_next = transition_model(i,j,action,2*index);
			j_next = transition_model(i,j,action,2*index+1);
			
			total_reward += reward[i_next][j_next];
			
			if (map[i_next][j_next] == 2)
				break;
			
			count_move++;
			total_move++;
			
			i = i_next;
			j = j_next;
			action = policy[i][j];
		}
		
		if (count_move == max_move)
		{
			if (total_move > n*max_move)
			{
				std::cout << "Increase max_move and try playing the game again!" << std::endl;
				break;
			}
		}
		else
		{
			std::cout << "Game number: " << game_number << ",\t total reward: " << total_reward << std::endl;
			game_number++;
			rewards[game_number] = total_reward;
		}
	}
	
	// construct xc, nc
	double reward_max = rewards[0], reward_min = rewards[0], bin_size;
	
	for (unsigned int i = 0; i < n; ++i)
	{
		if (rewards[i] > reward_max)
			reward_max = rewards[i];
		
		if (rewards[i] < reward_min)
			reward_min = rewards[i];
	}
	
	bin_size = (reward_max-reward_min)/bin;
	
	for (unsigned int i = 0; i < bin; ++i)
	{
		xc[i] = (i+0.5)*bin_size;
		nc[i] = 0;
	}
	
	for (unsigned int i = 0; i < n; ++i)
	{
		unsigned int index = floor((rewards[i]-reward_min)/bin_size);
		nc[index]++;
	}
	
	double xc_scale = (xc[bin-1]-xc[0]);
	
	for (unsigned int i = 0; i < bin; ++i)
		xc[i] = 0.1 + 0.8*xc[i]/xc_scale;
	
	double nc_max = nc[0];
	
	for (unsigned int i = 1; i < bin; ++i)
		if (nc[i] > nc_max)
			nc_max = nc[i];
	
	for (unsigned int i = 0; i < bin; ++i)
		nc[i] = 0.9*nc[i]/nc_max;	
	
	std::ofstream filewrite("histogram.dat", std::ios::out);
	filewrite.flags(std::ios::fixed);
	filewrite.precision(2);
	
	if ( !filewrite )
	{
		std::cout << "File cannot be opened!" << std::endl;
		exit(1);
	}
	
	for (unsigned int i = 0; i < bin; ++i)
		filewrite << "(" << xc[i] << "," << nc[i] << ")" << std::endl;
	
	filewrite.close();
	
	// write histogram.tex file
	std::ofstream histogramwrite("histogram.tex", std::ios::out);
	histogramwrite.flags(std::ios::fixed);
	histogramwrite.precision(2);
	
	if ( !histogramwrite )
	{
		std::cout << "File cannot be opened!" << std::endl;
		exit(1);
	}
	
	histogramwrite << "\\documentclass[pstricks,border=12pt]{standalone}" << std::endl;
	histogramwrite << "\\usepackage{pstricks-add}" << std::endl;
	
	histogramwrite << "\\begin{document}" << std::endl;
	histogramwrite << "\\psset{xunit=1,yunit=1}" << std::endl;
	histogramwrite << "\\psset{ticks=none,labels=none}" << std::endl;
	histogramwrite << "\\readdata\\data{histogram.dat}" << std::endl;
	
	histogramwrite << "\\begin{pspicture}(0,0)(1.0,1.0)" << std::endl;
	histogramwrite << "\\listplot[plotstyle=bar,barwidth=0.03,linecolor=blue,linewidth=0.05pt, fillstyle=solid,fillcolor=blue!40]{\\data}" << std::endl;
	histogramwrite << "\\psaxes[linewidth=0.05pt]{->}(0,0)(1.1,1.1)" << std::endl;
	
	histogramwrite << "\\rput(0.5,-0.1){\\fontsize{0.001pt}{0.001pt}$R$}" << std::endl;
	histogramwrite << "\\rput{90}(-0.1,0.5){\\fontsize{0.001pt}{0.001pt}$f$}" << std::endl;
	histogramwrite << "\\end{pspicture}" << std::endl;
	histogramwrite << "\\end{document}" << std::endl;
	
	histogramwrite.close();
	
	// plot optimal policy with value function
	plot_policy_value_reward(map,policy,reward,value,nx,ny);
	
	deallocate_memory(xc,bin);
	deallocate_memory(nc,bin);
	deallocate_memory(rewards,n);
	
	deallocate_memory(map,nx,ny);
	deallocate_memory(policy,nx,ny);
	deallocate_memory(reward,nx,ny);
	deallocate_memory(value,nx,ny);
	
	return 0;
}

//_______________________________________________________________________________
// Plot a policy and value matrix
//_______________________________________________________________________________
void plot_policy_value_reward ( unsigned int **map, 
								unsigned int **policy, 
								double **reward, 
								double **value, 
								const unsigned int nx, 
								const unsigned int ny)
{
	const double h = 2.0;
	
	const double wx = h*nx, wy = h*ny, arrow = 0.3;
	
	std::ofstream filewrite("draw_policy_reward_value.tex", std::ios::out);
	filewrite.flags(std::ios::fixed);
	filewrite.precision(2);
	
	if ( !filewrite )
	{
		std::cout << "File cannot be opened!" << std::endl;
		exit(1);
	}
	
	filewrite << "\\documentclass[pstricks,border=12pt]{standalone}" << std::endl << std::endl;
	filewrite << "\\usepackage{pstricks-add}" << std::endl << std::endl;
	filewrite << "\\begin{document}" << std::endl << std::endl;
	filewrite << "\\begin{pspicture}(" << -0.5 << "," << -wx-2.0 << ")(" << wy+0.5 << "," << wx+0.5 << ")" << std::endl;
	
	// Initial policy
	filewrite << "\\rput(" << wy*0.5 << "," << wx+0.25 << "){Initial policy}" << std::endl;
	
	for (int i = 0; i < nx; ++i)
	{
		for (int j = 0; j < ny; ++j)
		{
			// plot tile with type (color)
			double xc = (j+0.5)*h;
			double yc = wx - (i+0.5)*h;
			std::string color = (i == 0 && j == 0 ? "green" : (map[i][j] == 0 ? "cyan" : (map[i][j] == 1 ? "red" : (map[i][j] == 2 ? "blue" : "yellow"))));
			
			filewrite << "\\pspolygon[linecolor=black,fillstyle=solid,fillcolor=" << color 
			<< "](" << xc - 0.5*h << "," << yc - 0.5*h 
			<< ")(" << xc + 0.5*h << "," << yc - 0.5*h 
			<< ")(" << xc + 0.5*h << "," << yc + 0.5*h 
			<< ")(" << xc - 0.5*h << "," << yc + 0.5*h 
			<< ")" << std::endl;
			
			// plot policy (arrow)
			if ((map[i][j] == 0) || (map[i][j] == 3))
			{
				unsigned int p = random_integer(4);
				
				if (p == 0)
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc+arrow*h << "," << yc << ")(" 
							  << xc-arrow*h << "," << yc << ")" << std::endl;
				else if (p == 1)
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc << "," << yc+arrow*h << ")(" 
							  << xc << "," << yc-arrow*h << ")" << std::endl;
				else if (p == 2)
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc-arrow*h << "," << yc << ")(" 
							  << xc+arrow*h << "," << yc << ")" << std::endl;
				else
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc << "," << yc-arrow*h << ")(" 
							  << xc << "," << yc+arrow*h << ")" << std::endl;
			}
			
			// write tile reward and value
			if ((map[i][j] == 0) || (map[i][j] == 2) || (map[i][j] == 3))
			{
					filewrite << "\\rput(" << xc << "," << yc + 0.4*h << "){r=" << reward[i][j] << "}" << std::endl;
					filewrite << "\\rput(" << xc << "," << yc - 0.4*h << "){v=" << 0.0 << "}" << std::endl;
			}
			
			// write on goal tile and tiles with whole
			if (map[i][j] == 1)
			{
				filewrite << "\\rput(" << xc << "," << yc + 0.4*h << "){r=" << reward[i][j] << "}" << std::endl;
				filewrite << "\\rput(" << xc << "," << yc << "){H}" << std::endl;
			}
			
			if (map[i][j] == 2)
				filewrite << "\\rput(" << xc << "," << yc << "){Goal}" << std::endl;
		}
	}
	
	// Final policy
	filewrite << "\\rput(" << 0 << "," << -wx-1.5 << "){" << std::endl;
	filewrite << "\\rput(" << wy*0.5 << "," << wx+0.25 << "){Final policy}" << std::endl;
	
	for (int i = 0; i < nx; ++i)
	{
		for (int j = 0; j < ny; ++j)
		{
			// plot tile with type (color)
			double xc = (j+0.5)*h;
			double yc = wx - (i+0.5)*h;
			std::string color = (i == 0 && j == 0 ? "green" : (map[i][j] == 0 ? "cyan" : (map[i][j] == 1 ? "red" : (map[i][j] == 2 ? "blue" : "yellow"))));
			
			filewrite << "\\pspolygon[linecolor=black,fillstyle=solid,fillcolor=" << color 
			<< "](" << xc - 0.5*h << "," << yc - 0.5*h 
			<< ")(" << xc + 0.5*h << "," << yc - 0.5*h 
			<< ")(" << xc + 0.5*h << "," << yc + 0.5*h 
			<< ")(" << xc - 0.5*h << "," << yc + 0.5*h 
			<< ")" << std::endl;
			
			// plot policy (arrow)
			if ((map[i][j] == 0) || (map[i][j] == 3))
			{
				if (policy[i][j] == 0)
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc+arrow*h << "," << yc << ")(" 
							  << xc-arrow*h << "," << yc << ")" << std::endl;
				else if (policy[i][j] == 1)
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc << "," << yc+arrow*h << ")(" 
							  << xc << "," << yc-arrow*h << ")" << std::endl;
				else if (policy[i][j] == 2)
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc-arrow*h << "," << yc << ")(" 
							  << xc+arrow*h << "," << yc << ")" << std::endl;
				else
					filewrite << "\\psline[linecolor=blue,arrowscale=2,ArrowFill=true]{->}(" 
							  << xc << "," << yc-arrow*h << ")(" 
							  << xc << "," << yc+arrow*h << ")" << std::endl;
			}
			
			// write tile reward and value
			if ((map[i][j] == 0) || (map[i][j] == 2) || (map[i][j] == 3))
			{
					filewrite << "\\rput(" << xc << "," << yc + 0.4*h << "){r=" << reward[i][j] << "}" << std::endl;
					filewrite << "\\rput(" << xc << "," << yc - 0.4*h << "){v=" << value[i][j] << "}" << std::endl;
			}
			
			// write on goal tile and tiles with whole
			if (map[i][j] == 1)
			{
				filewrite << "\\rput(" << xc << "," << yc + 0.4*h << "){r=" << reward[i][j] << "}" << std::endl;
				filewrite << "\\rput(" << xc << "," << yc << "){H}" << std::endl;
			}
			
			if (map[i][j] == 2)
				filewrite << "\\rput(" << xc << "," << yc << "){Goal}" << std::endl;
		}
	}
	
	filewrite << "}" << std::endl;
	
	filewrite << "\\end{pspicture}" << std::endl;
	filewrite << "\\end{document}" << std::endl;
	
	filewrite.close();
}
