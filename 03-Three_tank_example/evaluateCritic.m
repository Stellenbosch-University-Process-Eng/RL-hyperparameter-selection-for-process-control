% evaluate the approximated value function at the current state
function [V_S,yrnj] = evaluateCritic(NN,State_1,State_2,State_3)  

    % FORWARD PASS BEGIN
    % loop through the network layers
    for r = 1:1:NN.L

        yrnj = evaluateRBFhiddenlayer_three_states(NN,State_1,State_2,State_3); % evaluate the output from the RBF hidden layer 

        % loop through the neurons in the output layer
        for j_output_fw = 1:1:NN.k_output
            %% add forward computations
            % compute the output of the linear combiner at the jth
            % neuron in layer r at time instant (training sample) n
            z_rnj_outer(j_output_fw) = ...
                NN.output_layer_parameters(:)'*...
                [1;( yrnj(1:1:NN.k_hidden) )'];

            % compute the output after passing the result through
            % the activation function 
            if NN.activation_type == 1
                yrnj_output =   NN.linearActM*z_rnj_outer; % linear activation (unbounded outputs);  

            elseif NN.activation_type == 2
                yrnj_output = 1/(1 + exp(-1*NN.a*z_rnj_hidden(j_hidden_fw)));

            else 
                yrnj_output =   NN.linearActM*z_rnj_outer; % set default as linear activation

            end % end activation of output node   

            V_S = yrnj_output;

        end % end loop through the neurons in the output layer

    end % end loop through the number of network layers

    % FORWARD PASS END
            
end