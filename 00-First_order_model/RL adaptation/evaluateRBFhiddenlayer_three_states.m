function yrnj = evaluateRBFhiddenlayer_three_states(NN,State_1,State_2,State_3,idxVec,isSoftActive)
% CHANGES:  If evaluation is for soft active region, do not include
% any additional states.
    if isSoftActive == 1
        idxVec = 'NNN'; % do not add any additional states to the soft active region (2023-06-28)
    end
    % loop through the RBF neurons
    for j_hidden_fw = 1:1:NN.k_hidden
        if j_hidden_fw <= NN.k_hidden_warm % 2023-06-06
            % output from hidden layer activation function (2022-10-25)
            quadratic_term_X = ( NN.hidden_layer_parameters(2,j_hidden_fw) - State_1 )^2;  % first term of exp argument, 2023-06-06
            quadratic_term_Y = ( NN.hidden_layer_parameters(3,j_hidden_fw) - State_2 )^2;  % second term of exp argument, 2023-06-06
            quadratic_term_Z = ( NN.hidden_layer_parameters(4,j_hidden_fw) - State_3 )^2;  % third term of exp argument
            argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z); % exp argument, 2023-06-06
    
        else % if past the nodes
            switch idxVec
                case {'YNN'} % only SP as additional state 
                    quadratic_term_SP = ( NN.hidden_layer_parameters(4,j_hidden_fw) - State_3 )^2; % third term of exp argument, 2023-06-04
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_SP ); % exp argument, 2022-10-25 (updated 2023-06-04)
                
                case {'YYN'} % SP and Fin as additional states 
                    quadratic_term_SP = ( NN.hidden_layer_parameters(4,j_hidden_fw) - State_3 )^2; % third term of exp argument, 2023-06-04
                    quadratic_term_Fin = ( NN.hidden_layer_parameters(5,j_hidden_fw) - State_4 )^2; % fourth term of exp argument, 2023-06-09
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_SP + quadratic_term_Fin); % exp argument, 2022-10-25 (updated 2023-06-04)
            
                case {'YNY'} % SP and H as additional states
                    quadratic_term_SP = ( NN.hidden_layer_parameters(4,j_hidden_fw) - State_3 )^2; % third term of exp argument, 2023-06-04
                    quadratic_term_H = ( NN.hidden_layer_parameters(6,j_hidden_fw) - State_5 )^2; % fifth term of exp argument, 2023-06-12
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_SP + quadratic_term_H); % exp argument, 2022-10-25 (updated 2023-06-04)                

                case {'YYY'} % SP, Fin, and H as additional states
                    quadratic_term_SP = ( NN.hidden_layer_parameters(4,j_hidden_fw) - State_3 )^2; % third term of exp argument, 2023-06-04
                    quadratic_term_Fin = ( NN.hidden_layer_parameters(5,j_hidden_fw) - State_4 )^2; % fourth term of exp argument, 2023-06-09
                    quadratic_term_H = ( NN.hidden_layer_parameters(6,j_hidden_fw) - State_5 )^2; % fifth term of exp argument, 2023-06-12
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_SP + quadratic_term_Fin + quadratic_term_H); % exp argument, 2022-10-25 (updated 2023-06-04)
 
                case {'NYY'} % Fin and H as additional states
                    quadratic_term_Fin = ( NN.hidden_layer_parameters(5,j_hidden_fw) - State_4 )^2; % fourth term of exp argument, 2023-06-09
                    quadratic_term_H = ( NN.hidden_layer_parameters(6,j_hidden_fw) - State_5 )^2; % fifth term of exp argument, 2023-06-12
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_Fin + quadratic_term_H); % exp argument, 2022-10-25 (updated 2023-06-04)

                case {'NYN'} % only Fin as additional state
                    quadratic_term_Fin = ( NN.hidden_layer_parameters(5,j_hidden_fw) - State_4 )^2; % fourth term of exp argument, 2023-06-09
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_Fin ); % exp argument, 2022-10-25 (updated 2023-06-04)

                case {'NNY'} % only H as additional state
                    quadratic_term_H = ( NN.hidden_layer_parameters(6,j_hidden_fw) - State_5 )^2; % fifth term of exp argument, 2023-06-12
                    argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y + quadratic_term_Z + quadratic_term_H ); % exp argument, 2022-10-25 (updated 2023-06-04)


                case {'NNN'} % no additional states
                % do nothing
            end % end switch case (2023-06-13)
                        
        end
            yrnj(j_hidden_fw) = exp(argument_for_exp); % output of hidden layer activation function, 2022-10-25 (moved 2023-06-06)
    end % end loop through the neurons in the hidden layer

end