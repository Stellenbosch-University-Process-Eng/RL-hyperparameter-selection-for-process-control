%% Script used to initialise the soft-active region.
%% Name: Edward Bras
%% Date: 2024-09-04
clc;clear;close all;

%% load controller action section
% specify path to warm-starting policy
filename_warm_policy = "C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\PID_warm_first_order_model.mat";

% load warm-starting policy
load(filename_warm_policy);
NN.k_hidden_warm = NN.k_hidden;     % no cold-starting node addition
NN.activation_type = 1;             % set output activation to linear
NN.linearActM = 1;    

%% load structures used for state- and action scaling
% specify paths for preprocessing- and postprocessing data
filename_state_scaling_structure = "C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\state_scaling_structure.mat"; % state scaling
filename_control_input_scaling_structure = "C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\action_scaling_structure.mat"; % control input scaling 

% load preprocessing- and postprocessing data
load(filename_state_scaling_structure);         % load state scaling data
load(filename_control_input_scaling_structure); % load control input scaling data

%% PI control policy
% controller tuning
param.Kc = 0.01;         % PID controller gain
param.TI = 0.1;          % PID controller integral time
param.Td = 1;            % PID controller derivative timme
param.PID_bias = 0;      % controller bias

PID = @(e,i,d) param.Kc*( e + (1/param.TI)*i - param.Td*d) + param.PID_bias; % PID control equation

%% parameters for tanh output layer activation (2023-06-02)
tanhPar.a = 1;              % absolute value of maximum and minimum of tanh activation function
tanhPar.c = 2;              % "steepness" of tanh activation function

%% Define sigmoid section of actor network 
% RBF specifications
min_error = -1;%-0.2;
min_I = -1;%-0.2;
max_error = 1;%0.2;
max_I = 1;%0.2;

% width specification
uniform_RBF_width = 2;%10;

SIG.NN.k_output = 1;              % number of neurons in the output layer
SIG.NN.alpha = 1e-5;              % step size for network training
SIG.NN.L = 2;                     % number of layers (excluding the input layer)
SIG.NN.linearActM = 1;
SIG.NN.activation_type = 1;

SIG.NN.dont_adjust_output_bias = 0; % set equal to one if output layer bias must remain constant (2023-06-01)
SIG.NN.linearRBF = 0; % set equal to one if only heights of RBFs must be adjusted (2023-06-02)

% create a regular grid
sqr_root_of_num_hidden = 4; % square root of the number of hidden nodes 
SIG.NN.k_hidden = sqr_root_of_num_hidden^2; % number of hidden nodes
SIG.NN.hidden_layer_parameters = zeros(3,(sqr_root_of_num_hidden)^2); % matrix containing hidden layer parameters 
error_dim = linspace(min_error,max_error,sqr_root_of_num_hidden); % number of error coordinates 
int_error_dim = linspace(min_I,max_I,sqr_root_of_num_hidden); % number of integral error coordinates 
[ERR,intERR] = ndgrid(error_dim,int_error_dim); % create a grid of basis function locations 
aa = reshape(ERR,1,( sqr_root_of_num_hidden )^2); % change error coordinates to a row vector 
bb = reshape(intERR,1,( sqr_root_of_num_hidden )^2); % change integral error coordinates to a row vector 
SIG.NN.hidden_layer_parameters(1,:) = uniform_RBF_width*ones(1,sqr_root_of_num_hidden^2); % populate initial width parameters 
SIG.NN.hidden_layer_parameters(2,:) = aa; % populate initial centre locations for error 
SIG.NN.hidden_layer_parameters(3,:) = bb; % populate initial centre locations for integral error 

% initialize all parameters of the output layer
SIG.NN.output_layer_parameters = [0;1.5*ones(SIG.NN.k_hidden,1)]; % initialize output layer parameters 

%% start creating visualization
% lower- and upper bound of unscaled states
L_S1 = -1;
L_S2 = -100;
L_S3 = -10;
H_S1 = 1;
H_S2 = 100;
H_S3 = 10;

resolution = 100; % resolution used for visualisations

ss1 = linspace(L_S1,H_S1,resolution);       % range for E
ss2 = linspace(L_S2,H_S2,resolution);       % range for I
ss3 = linspace(L_S3,H_S3,resolution);       % range for D
[SS1,SS2,SS3] = ndgrid(ss1,ss2,ss3);
for outer = 1:1:size(SS1,1)
    for inner = 1:1:size(SS2,1)
        % scale states
        [InputsScaled,~] = mapminmax('apply',[SS1(outer,inner),SS2(outer,inner),SS3(outer,inner)]',PS_states); 

        % evaluate controller action section
        [action,~,~] = evaluate_ReLU_tanh_three_inputs_one_output(NN,InputsScaled(1),InputsScaled(2),InputsScaled(3)); % warm start
        
        % scale control inputs back to actual numerical values (2023-11-26)
        [true_Us,~] = mapminmax('reverse',action,PS_actions);
        u_RL(outer,inner) = true_Us(1); % scale control action to true range

        % evaluate soft active region
        h(outer,inner) = RBF_tanh_evaluateActor(SIG.NN,InputsScaled(1),InputsScaled(2),tanhPar);
        
        % evaluate PI control policy
        u_PID(outer,inner) = PID(SS1(outer,inner),SS2(outer,inner),SS3(outer,inner));

        % evaluate applied control action
        u_C(outer,inner) = u_RL(outer,inner)*h(outer,inner) + u_PID(outer,inner)*(1-h(outer,inner));

    end
end

%% plots
% create grid of scaled states over which to visualise the policy sections
[InputsScaled_L,~] = mapminmax('apply',[L_S1,L_S2,L_S3]',PS_states); % scale lower- and upper S1 bounds
[InputsScaled_H,~] = mapminmax('apply',[H_S1,H_S2,H_S3]',PS_states); % scale lower- and upper S2 bounds

ssc_1 = linspace(InputsScaled_L(1),InputsScaled_H(1),size(ss1,2));
ssc_2 = linspace(InputsScaled_L(2),InputsScaled_H(2),size(ss2,2));
[SSC_1,SSC_2] = meshgrid(ssc_1,ssc_2);

L_x_vis = -10;
H_x_vis = 10;

subplot(2,2,1)
msh_1 = mesh(SSC_1,SSC_2,h(:,:)); 
msh_1.EdgeColor = 'k';

hold on;
grid on;
set(gca,'GridAlpha',0.8);

xlabel("E^' (-)"); ylabel("I^' (-)");
zlabel('h (-)');
set(gca,'fontsize',15);
set(gcf,'Color','white'); 

subplot(2,2,2)
msh_2 = mesh(SSC_1,SSC_2,u_C(:,:)); 
msh_2.EdgeColor = 'k';

hold on;
grid on;
set(gca,'GridAlpha',0.8);

xlabel("E^' (-)"); ylabel("I^' (-)");
zlabel("a = u_C (-)");
set(gca,'fontsize',15);
set(gcf,'Color','white'); 

subplot(2,2,3)
tanhF = @(z) tanhPar.a*tanh(tanhPar.c*z);
zz = linspace(-10,10,1000);
plot(zz,tanhF(zz),'LineWidth',3,'Color','k');
set(gca,'fontsize',10); 
set(gcf,'Color','white'); 

xlbl = xlabel('z (-)'); 
xlbl.FontSize = 15;

ylbl = ylabel('atanh(cz)');
ylbl.FontSize = 15;

%%
% function to obtain an action at the current state
% State_1 = error, State_2 = integral of error
function Action = RBF_tanh_evaluateActor(NN,State_1,State_2,tanhPar)

    % FORWARD PASS BEGIN
    % loop through the network layers
    for r = 1:1:NN.L

        % loop through the RBF neurons
        for j_hidden_fw = 1:1:NN.k_hidden
            % output from hidden layer activation function (2022-10-25)
            quadratic_term_X = ( NN.hidden_layer_parameters(2,j_hidden_fw) - State_1 )^2;  % first term of exp argument, 2022-10-25
            quadratic_term_Y = ( NN.hidden_layer_parameters(3,j_hidden_fw) - State_2 )^2;  % second term of exp argument, 2022-10-25
            argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y); % exp argument, 2022-10-25
            yrnj(j_hidden_fw) = exp(argument_for_exp); % output of hidden layer activation function, 2022-10-25

        end % end loop through the neurons in the hidden layer

        % loop through the neurons in the output layer
        for j_output_fw = 1:1:NN.k_output
            %% add forward computations
            % compute the output of the linear combiner at the jth
            % neuron in layer r at time instant (training sample) n
            z_rnj_outer(j_output_fw) = ...
                NN.output_layer_parameters(:)'*...
                [1;( yrnj(1:1:NN.k_hidden) )'];

            yrnj_output = tanhPar.a*tanh(tanhPar.c*z_rnj_outer(j_output_fw));
            Action = yrnj_output;

        end % end loop through the neurons in the output layer

    end % end loop through the number of network layers

    % FORWARD PASS END
            
end