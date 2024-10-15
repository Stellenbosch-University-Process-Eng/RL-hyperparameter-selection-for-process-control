%% Script used to simulate closed-loop control of the dimensionless FOPTD 
%% process model using the warm-started PID controller.
%% Name: Edward Bras
%% Date: 2024-10-09

clc;clear;close all;
rng(1)

tic 

%% specify path to warm-starting policy
filename_warm_policy = "C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\00-warm starts at dead times\PID_warm_dt_0.mat";%"C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\PID_warm_first_order_model.mat";

%% load warm-starting policy
load(filename_warm_policy);
NN.k_hidden_warm = NN.k_hidden; % no cold-starting node addition
NN.activation_type = 1; % set output activation to linear
NN.linearActM = 1;    

% load(filename_warm_net_obj);

%% define model parameters
param.Kp = 1;
param.dead_time = 0;
param.tau = 10;%0.5;

param.char_time = param.tau + param.dead_time;
param.Dimless_dead_time = param.dead_time/(param.tau + param.dead_time);

%% initialise states
% RL agent
E_SS = 0; % steady-state feedback error
I_SS = 0; % steady-state integral error
D_SS = 0; % steady-state derivative of CV

% model states
Y_SS = 0; % steady-state model output

% initial controller action
a_SS = 0; % initial value of controller action

S0 = [E_SS,I_SS,D_SS];          % nominal states (RL agent)
Mx0 = [Y_SS,I_SS];    % nominal states for dynamic model
u0 = a_SS;               % nominal inputs to the model
param.SP = Y_SS;           % set point

%% simulate closed-loop control
S_CL_trajectory = S0;          % initialize liquid height trajectory 
a_CL_trajectory = u0;          % initialize MV trajectory
Mx_CL_trajectory = Mx0;        % initialize trajectory of model states
SP_trajectory = param.SP;      % initialize SP trajectory

% number of entries in tspan vector
nmberTspanEntries = 100;

numerator_upper_time = 100;%1000;
Ts = 0.05;%0.1; % sampling period
Tf = round(numerator_upper_time/Ts);

% create FIFO queue for dead time
lag = param.Dimless_dead_time + (Ts/2); %param.dead_time; 
lag_k = round(lag/Ts);
lagVector = zeros(lag_k,1);
lagVector(:,1) = a_SS;

% Sample SP values (Ca')
abs_max_SP = 1;
spSample.low = 1;%-1*abs_max_SP;
spSample.high = 1;%abs_max_SP;
spSample.nmberTimes = 1;

spSample = sampleSPTimes_and_Values(spSample,Tf); % generate SP samples

% specify paths for preprocessing- and postprocessing data
filename_state_scaling_structure = "C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\00-warm starts at dead times\state_scaling_PID_warm_dt_0.mat"; %"C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\state_scaling_structure.mat"; % state scaling
filename_control_input_scaling_structure = "C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\00-warm starts at dead times\action_scaling_PID_warm_dt_0.mat"; %"C:\Users\Edward\Stellenbosch University\Machine Learning at Process Engineering - Edward Bras (1)\Code\PhD code\14-Article 3 revised approach\00-First_order_model\PID warm start\action_scaling_structure.mat"; % control input scaling 

% load preprocessing- and postprocessing data
load(filename_state_scaling_structure); % load state scaling data
load(filename_control_input_scaling_structure); % load control input scaling data

for currentTimeStamp = 1:1:Tf
    % assign SP
    for i = 1:1:size(spSample.sampleTimes,2)
        if spSample.sampleTimes(i) == currentTimeStamp
            param.SP(1) = spSample.SP_samples(i);
        end
    end

    S_k = S_CL_trajectory(currentTimeStamp,:);      % RL agent states
    u_k = a_CL_trajectory(currentTimeStamp,:);      % RL agent action
    Mx_k = Mx_CL_trajectory(currentTimeStamp,:);    % dynamic model states

    % scale states
    [InputsScaled,~] = mapminmax('apply',[S_k(1),S_k(2),S_k(3)]',PS_states); % scale inputs

    % evaluate neural network (2023-11-26)
    [action,~,~] = evaluate_ReLU_tanh_three_inputs_one_output(NN,InputsScaled(1),InputsScaled(2),InputsScaled(3));

    % scale control inputs back to actual numerical values (2023-11-26)
    [true_Us,~] = mapminmax('reverse',action,PS_actions);
    true_action = true_Us(1); % scale control action to true range

    % update FIFO queue
    lagVector = circshift(lagVector,1);
    lagVector(1,1) = true_action;
    true_action_lagged = lagVector(end,1);
        
    % implement first control move from optimized trajectory
    tspan = linspace(currentTimeStamp*Ts,(currentTimeStamp + 1)*Ts,nmberTspanEntries);
    [t,Output] = ode45(@(t,y) dimless_ODE_first_order_tf_with_I(t,y,param,true_action_lagged,param.SP),tspan,[Mx_k(1,1),Mx_k(1,2)]');
    
    % calculate dCV/dt
    dYdt = zeros(2,size(t,1));
    for i = 1:length(t)
        dYdt(:,i) = dimless_ODE_first_order_tf_with_I(t(i),Output(i),param,true_action_lagged,param.SP);
    end

    Mx_CL_trajectory = [Mx_CL_trajectory;Output(end,:)]; % update history of dynamic model states

    S_1_k_plus_one = param.SP(1) - Output(end,1);
    S_2_k_plus_one = Output(end,2);
    S_3_k_plus_one = dYdt(1,end); %dy(end,1); % derivative of CV

    S_append = [S_1_k_plus_one,S_2_k_plus_one,S_3_k_plus_one];
    % extend saved trajectories
    S_CL_trajectory = [S_CL_trajectory;S_append];
    a_CL_trajectory = [a_CL_trajectory;true_action];
    SP_trajectory = [SP_trajectory;param.SP];
    fprintf('\n %d \n',currentTimeStamp);

end

%% plots
subplot(2,2,1)
stairs(0:Ts:numerator_upper_time,S_CL_trajectory(:,1),'k-','LineWidth',2);
set(gca,'gridAlpha',0.8,'FontSize',25); set(gcf,'Color','w');
grid off;
yline(0,'b--','LineWidth',2);

lgnd_1 = legend("E^' (kmol/m^3)","Goal");

xlabel("t' (-)"); ylabel("E^' (kmol/m^3)");

xlim([0,numerator_upper_time]);

subplot(2,2,2)
stairs(0:Ts:numerator_upper_time,Mx_CL_trajectory(:,1),'k-','LineWidth',2); hold on;
stairs(0:Ts:numerator_upper_time,SP_trajectory,'b--','LineWidth',2);

set(gca,'gridAlpha',0.8,'FontSize',25);
grid off;

lgnd_2 = legend("E (-)","SP (-)");

xlabel("t' (-)"); ylabel("Y (-)");

xlim([0,numerator_upper_time]);

subplot(2,2,3)
plot(0:Ts:numerator_upper_time,a_CL_trajectory,'k-','LineWidth',2);
xlabel("t' (-)"); ylabel("a (-)");
set(gca,'gridAlpha',0.8,'FontSize',25);

toc

%% functions
% function used to sample SP values
function spSample = sampleSPTimes_and_Values(spSample,nmberOfSteps)
    % determine DV changes and times of these changes
    spSample.sampleTimes = randi([1,nmberOfSteps],1,spSample.nmberTimes);
    spSample.SP_samples = spSample.low + (spSample.high - spSample.low)*rand(1,spSample.nmberTimes);

end