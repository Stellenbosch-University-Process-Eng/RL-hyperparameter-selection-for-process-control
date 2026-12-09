%% Code used to adapt a warm-started policy generated using PID control.
%% Case Study 1 --> First-order process dynamics.
%% Name: Edward Bras
%% Date: 2024-09-04
clc;clearvars -except ans;close all;
rng(1)

%% set interval between reported step numbers 
param.reportingVec = 1000:1000:1e6;      

tic % start measuring wall time

%% start parallel pool, 2022-10-17
myPool = parpool('local'); 

%% average reward hyperparameters
param.avgRAlpha = 0.5;                        % learning rate used to update the average reward 
param.avgR = 0;                               % initialize average reward 
param.critAlpha = 0.5;                        % set critic learning rate  

%% Below parameters are only applicable to tanh activation in the soft active region
% parameters for tanh output layer activation
param.tanhPar.a = 1; % absolute value of maximum and minimum of tanh activation function
param.tanhPar.c = 2; % "steepness" of tanh activation function  

%% parameter values and steady state determination
% dynamic model's parameters
exogenous_init.V = 35;
exogenous_init.FB = 6.9;
exogenous_init.SP = 3;
exogenous_init.Kv = 0.28;
exogenous_init.xA_A = 100;

exogenous_init.xA_B = 1; % DV

exogenous_init.v_SS = 0.5; % MV

%% PID controller tuning parameters
% IMC PID tuning parameters
[tuning,FOPTD_model] = tune_PID_for_three_tank(exogenous_init);

param.Kc = tuning.K_c;
param.TI = tuning.T_I;
param.Td = tuning.T_D;

param.PID_bias = exogenous_init.v_SS;

%% initialise states
% RL agent
param.E_SS = 0; % steady-state feedback error
param.I_SS = 0; % steady-state integral error
param.D_SS = 0; % steady-state derivative of CV

% obtain model steady state for control action matching tuning.Ib; E = I = 0
% initial guesses.
% NOTE: initial integral error should be zero

% define model function handle
modelFcn = @simulate_three_tank_process;

% define dCVdt calculation and model indeces
getdCVdt = @(X, u, exogenous) (exogenous.Kv*u + exogenous.FB)*( X(2) - X(3) )/exogenous.V;
getCVIndex = @(X,exogenous) 3; % index of model output giving CV
getIindex = @(X,exogenous) 4;  % index of model output giving I

X_SS_guess = zeros(4,1); % model states

t_ss_start = 0; % start time for determining steady state
t_ss_end = 1e4; % end time for determining steady state
[~, X_det_SS] = modelFcn(t_ss_start,t_ss_end,X_SS_guess,exogenous_init.v_SS,exogenous_init);

% model states
param.X_1_SS = X_det_SS(end,1);
param.X_2_SS = X_det_SS(end,2);
param.Y_SS = X_det_SS(end,getCVIndex(X_det_SS,exogenous_init)); % steady-state model output

% initial controller action
a_SS = exogenous_init.v_SS; % initial value of controller action

param.SP = param.Y_SS;           % set point

%% target action offset allowed for exploration purposes 
time_Steps_between_exploration_step = 10000;%100000;
param.explorationStepVec = 1:time_Steps_between_exploration_step:1e6; % time interval beween two successive exploratory changes in integral error 

param.minExpl = a_SS - 0.01;     
param.maxExpl = a_SS + 0.01;    
param.Point_A = -3;             
param.Point_B = 3;              
param.numLoops = 1000;          
param.Tolerance = 0.01;         

%% RL agent training settings
param.sampling_period = 0.015543*FOPTD_model.char_time;  % execution period of the controller
param.Tf_desired = 80000; % desired number of training interactions
param.nmberOfSteps = param.Tf_desired*param.sampling_period; % calculate simulated time required for number of interactions
param.Tf = round(param.nmberOfSteps/param.sampling_period); % number of controller executions (Tf) is the number of (increment one) time steps divided by the sampling period
fprintf('\n# Training steps per agent (round(#steps/Ts)) = %d\n',param.Tf);

param.Tf_original = param.nmberOfSteps/0.05;

%% initialise actor network
[actor.NN,~,param.PS_states,param.PS_actions] = fit_NN_to_PID(param);
actor.NN.stdDev_defined = 0.005;        % standard deviation used when sampling exploratory actions

SIG = initialize_h_net(param.PS_states,param);
SIG.NN.alpha = 0.9;                     % learning rate for sigmoid section of the policy 
SIG.NN.stdDev_defined = 0.005;          % standard deviation added to outputs of the sigmoid network

%% initialize critic parameters 
low_centre_scaled = -1;
high_centre_scaled = 1;
critic = createCriticFromScratch(low_centre_scaled,high_centre_scaled,param.critAlpha);

%% initialize number of nodes that are warm started
actor.NN.k_hidden_warm = actor.NN.k_hidden;     % set warm hidden nodes equal to total number of hidden nodes 
critic.NN.k_hidden_warm = critic.NN.k_hidden;   % set warm hidden nodes equal to total number of hidden nodes 
SIG.NN.k_hidden_warm = SIG.NN.k_hidden;         % set warm hidden nodes equal to total number of hidden nodes 

%% create FIFO queue for dead time
lag = 0; % FOPTD model used for tuning, three-tank process simulated without lag
%FOPTD_model.phi_0 + (param.sampling_period/2); 
lag_k = round(lag/param.sampling_period);
lagVector = zeros(lag_k,1);
lagVector(:,1) = a_SS;

%% specify SP sampling
% parameters used for SP selection
abs_max_SP = 1;
spSample.setPoint_low = 1.5; %0;
spSample.setPoint_high = 4.5; %abs_max_SP;
spSample.nmberTimes = 160;
spSample.stepLim = 1; % step size constraint incorporated on 2024-12-04

% parameters used for DV selection
dvSample.DV_low = exogenous_init.xA_B - 0.3;
dvSample.DV_high = exogenous_init.xA_B + 0.3;
dvSample.nmberTimes = 0;
 
%% initialize the resolution at which policies must be saved (2022-10-17)
Policies.savingInterval = 100; % after how many successive controller executions should each policy be saved
Policies.nmberIntervals = param.Tf/Policies.savingInterval; % the number of policies that should be saved
Policies.savingSteps = Policies.savingInterval.*(1:1:Policies.nmberIntervals); % vector containing the instances of controller execution for which policies must be saved

%% initialize the resolution at which agent experience must be saved
Experience.savingInterval = 1;  % after how many successive controller executions should each experience data set be saved
Experience.nmberIntervals = param.Tf/Experience.savingInterval; % the number of agent experience data sets that should be saved
Experience.savingSteps = Experience.savingInterval.*(1:1:Experience.nmberIntervals); % vector containing the instances of controller execution for which experience must be saved

%% initialize counters and levels for the actor learning rate
nmberOfStepSizeLevels = 10;     % number of step size levels to consider
low_stepSizeBound = 0;          % lower bound for step sizes
first_entry = 5e-4;             % gradient of the geometric series used for learning rates 
arg = 1.4;                      % constant ratio

hyperparameterValues = [low_stepSizeBound,first_entry*arg.^(0:nmberOfStepSizeLevels-1)]; % step sizes at which to conduct training

% hyperparameterValues = [hyperparameterValues(1),hyperparameterValues(5),hyperparameterValues(10)];
% 
% nmberOfStepSizeLevels = size(hyperparameterValues,2);

% hyperparameterValues = [first_entry/16,first_entry/8,first_entry/4,first_entry/2];

% hyperparameterValues = first_entry*arg.^(8);

%% define eligibility trace vectors
param.actor_lambda = 0;  % actor trace-decay parameter

% actor
param.trace_actor_hidden = zeros(size(actor.NN.hidden_layer_parameters,1),size(actor.NN.hidden_layer_parameters,2)); % eligibility trace for hidden layer parameters
param.trace_actor_output = zeros(size(actor.NN.output_layer_parameters,1),size(actor.NN.output_layer_parameters,2)); % eligibility trace for output layer parameters

%% define the number of control problems that must be considered
numberScenarios = 1; % number of SP sequences to consider

%%
simSeedOffset = 1;

for scenarioCntr = 1:1:numberScenarios

    fprintf('\n Scenario # %d.\n',scenarioCntr);

    %% train the agents
    parfor hyperparameterCntr = 1:nmberOfStepSizeLevels
        rng(scenarioCntr + simSeedOffset);  % rng(scenarioCntr); % rng(scenarioCntr+2); % rng(scenarioCntr+1);                                                                                                                                    % default random number stream on all workers 
        [example_agentExperience,example_Policy,p_out,example_Critic,example_SIG] = ...
            trainFunction(actor,SIG,critic,...
            param,spSample,dvSample,Policies,...
            hyperparameterValues(hyperparameterCntr),Experience,lagVector,modelFcn,exogenous_init,getdCVdt,getCVIndex,getIindex);
        out_Policies(hyperparameterCntr) = example_Policy;
        out_Critics(hyperparameterCntr) = example_Critic; % store value function 
        out_agent_Experience(hyperparameterCntr) = example_agentExperience;
        out_SIG(hyperparameterCntr) = example_SIG; % output from sigmoid portion of policy 
        p_outputs(hyperparameterCntr) = p_out; % eligibility traces
        
    end

    %% save training data for all cases
    if scenarioCntr == 1
        %% initialize variables used to store results of the different training scenarios
        all_scenarios_out_Policies = cell(numberScenarios,1);   % initialize variable saving policies
        all_scenarios_out_Critics = cell(numberScenarios,1);    % initialize variable saving value functions
        all_scenarios_out_Experience = cell(numberScenarios,1); % initialize variable saving agent experiences
        all_scenarios_out_SIG = cell(numberScenarios,1);        % initialize variable saving soft active region
        all_scenarios_p_outputs = cell(numberScenarios,1);      % initialize variable saving modelling parameters and eligibility traces

        %% allocate first entries
        all_scenarios_out_Policies{scenarioCntr} = out_Policies(1:1:nmberOfStepSizeLevels); % save policies
        all_scenarios_out_Critics{scenarioCntr} = out_Critics(1:1:nmberOfStepSizeLevels); % save value function
        all_scenarios_out_Experience{scenarioCntr} = out_agent_Experience(1:1:nmberOfStepSizeLevels); % save agent's experiences
        all_scenarios_out_SIG{scenarioCntr} = out_SIG(1:1:nmberOfStepSizeLevels);  % save soft active region
        all_scenarios_p_outputs{scenarioCntr} = p_outputs(1:1:nmberOfStepSizeLevels); % save modelling parameters and eligibility traces
    else
        all_scenarios_out_Policies{scenarioCntr} = out_Policies(1:1:nmberOfStepSizeLevels); % save policies
        all_scenarios_out_Critics{scenarioCntr} = out_Critics(1:1:nmberOfStepSizeLevels); % save value function
        all_scenarios_out_Experience{scenarioCntr} = out_agent_Experience(1:1:nmberOfStepSizeLevels); % save agent's experiences
        all_scenarios_out_SIG{scenarioCntr} = out_SIG(1:1:nmberOfStepSizeLevels);  % save soft active region
        all_scenarios_p_outputs{scenarioCntr} = p_outputs(1:1:nmberOfStepSizeLevels); % save modelling parameters and eligibility traces
    end

end

%%
delete(myPool)

dt_0_per_0Point05_test_dimless_FOPTD.all_R_data_test = cell(numberScenarios,nmberOfStepSizeLevels);
for j = 1:1:nmberOfStepSizeLevels % learning rate counter
    for i = 1:1:numberScenarios % scenario counter
        dt_0_per_0Point05_test_dimless_FOPTD.all_R_data_test{i,j}(:) = all_scenarios_out_Experience{i, 1}(j).R;
    end
end

% add parameter logging to output data
dt_0_per_0Point05_test_dimless_FOPTD.logging.FOPTD_mod = FOPTD_model;
dt_0_per_0Point05_test_dimless_FOPTD.logging.avgRAlpha = param.avgRAlpha;
dt_0_per_0Point05_test_dimless_FOPTD.logging.critAlpha = critic.NN.alpha;
dt_0_per_0Point05_test_dimless_FOPTD.logging.sampling_period = param.sampling_period;
dt_0_per_0Point05_test_dimless_FOPTD.logging.actorAlpha = hyperparameterValues;
dt_0_per_0Point05_test_dimless_FOPTD.logging.nmberOfSteps = param.nmberOfSteps;
dt_0_per_0Point05_test_dimless_FOPTD.logging.simSeedOffset = simSeedOffset;

% filename = '/scratch3/20068530/small_lr_twoProb_b_15_dt_09_per_0Point01.mat';
% save(filename,'dt_0_per_0Point05_test',"-v7.3");

toc 